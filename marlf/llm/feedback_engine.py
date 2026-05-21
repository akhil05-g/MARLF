"""LLM Feedback Engine — Full Vertex AI (Gemini) Implementation.

Evaluates agent behavior trajectories using Google Gemini and provides
structured feedback for reward shaping and coordination improvement.
No mock fallbacks — this is the real production engine.
"""

import json
import time
import logging
import hashlib
import os
from typing import Any, Dict, List, Optional

from marlf.llm.prompts import (
    FEEDBACK_SYSTEM_PROMPT,
    get_feedback_prompt,
    get_coordination_prompt,
    get_analysis_prompt,
)

logger = logging.getLogger(__name__)


class LLMFeedbackEngine:
    """Full production LLM feedback engine using Google Gemini via Vertex AI.

    Features:
    - Google Gemini API (gemini-2.0-flash / gemini-1.5-pro)
    - Structured JSON output parsing with fallback extraction
    - Response caching to minimize API costs
    - Exponential backoff retry logic
    - Token usage tracking
    - Rate limiting
    """

    def __init__(self, config: Dict[str, Any]):
        """Initialize the Gemini-powered feedback engine.

        Args:
            config: LLM configuration dictionary. Expected keys:
                - model: Gemini model name (default: gemini-2.0-flash)
                - api_key_env: Env var name for API key (default: GOOGLE_API_KEY)
                - temperature: Generation temperature (default: 0.3)
                - max_tokens: Max output tokens (default: 1024)
                - timeout: Request timeout in seconds (default: 60)
                - max_retries: Max retry attempts (default: 3)
                - cache_responses: Whether to cache (default: True)
        """
        self.config = config
        self.model_name = config.get("model", "gemini-2.0-flash")
        self.temperature = config.get("temperature", 0.3)
        self.max_tokens = config.get("max_tokens", 1024)
        self.timeout = config.get("timeout", 60)
        self.max_retries = config.get("max_retries", 5)
        self.cache_enabled = config.get("cache_responses", True)

        self._cache: Dict[str, str] = {}
        self._client = None
        self.total_calls = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._last_call_time = 0.0
        self._min_call_interval = 0.5  # Rate limit: min seconds between calls

        # Score calibration: normalize LLM scores relative to history
        # This fixes the negative bias where LLM gives -0.5 for normal exploration
        self._score_history: list = []
        self._score_window = config.get("score_calibration_window", 20)
        self._calibration_enabled = config.get("score_calibration", True)

        # Circuit breaker: skip LLM after N consecutive failures
        self._consecutive_failures = 0
        self._circuit_breaker_threshold = 3
        self._circuit_breaker_skip = 10  # Skip this many calls after tripping
        self._circuit_breaker_counter = 0
        self._total_failures = 0

        self._init_gemini()

    def _init_gemini(self):
        """Initialize Google Gemini client using the new google.genai SDK."""
        try:
            from google import genai
            from google.genai import types
        except ImportError:
            raise ImportError(
                "google-genai is required. Install with:\n"
                "  pip install google-genai"
            )

        api_key_env = self.config.get("api_key_env", "GOOGLE_API_KEY")
        api_key = os.environ.get("GOOGLE_CLOUD_API_KEY") or os.environ.get(api_key_env)

        if not api_key:
            raise ValueError(
                f"Google API key not found. Set 'GOOGLE_CLOUD_API_KEY' or '{api_key_env}' "
                f"environment variable.\nGet your key at: https://aistudio.google.com/apikey"
            )

        self._genai_client = genai.Client(
            vertexai=True,
            api_key=api_key,
        )
        self._genai_types = types

        logger.info(f"Gemini initialized: model={self.model_name}")

    def _rate_limit(self):
        """Enforce rate limiting between API calls."""
        now = time.time()
        elapsed = now - self._last_call_time
        if elapsed < self._min_call_interval:
            time.sleep(self._min_call_interval - elapsed)
        self._last_call_time = time.time()

    def _call_llm(self, prompt: str) -> str:
        """Call Gemini with retry logic, rate limiting, caching, and circuit breaker.

        Args:
            prompt: The prompt to send.

        Returns:
            Raw response text.

        Raises:
            RuntimeError: If all retry attempts fail and circuit breaker not active.
        """
        # Circuit breaker check
        if self._consecutive_failures >= self._circuit_breaker_threshold:
            self._circuit_breaker_counter += 1
            if self._circuit_breaker_counter <= self._circuit_breaker_skip:
                logger.warning(
                    f"Circuit breaker active — skipping LLM call "
                    f"({self._circuit_breaker_counter}/{self._circuit_breaker_skip})"
                )
                raise RuntimeError("Circuit breaker active")
            else:
                # Reset and retry
                logger.info("Circuit breaker reset — retrying LLM calls")
                self._consecutive_failures = 0
                self._circuit_breaker_counter = 0

        # Check cache
        if self.cache_enabled:
            cache_key = hashlib.md5(prompt.encode()).hexdigest()
            if cache_key in self._cache:
                logger.debug("Cache hit for prompt")
                return self._cache[cache_key]

        last_error = None
        for attempt in range(self.max_retries):
            try:
                self._rate_limit()

                types = self._genai_types
                result = self._genai_client.models.generate_content(
                    model=self.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=FEEDBACK_SYSTEM_PROMPT,
                        temperature=self.temperature,
                        max_output_tokens=self.max_tokens,
                        response_mime_type="application/json",
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(
                            disable=True,
                        ),
                    ),
                )

                # Track token usage
                if hasattr(result, "usage_metadata") and result.usage_metadata:
                    self.total_input_tokens += getattr(result.usage_metadata, "prompt_token_count", 0) or 0
                    self.total_output_tokens += getattr(result.usage_metadata, "candidates_token_count", 0) or 0

                try:
                    response_text = result.text
                except (TypeError, IndexError, AttributeError):
                    response_text = None

                if response_text is None:
                    # Gemini returned no text — try extracting from candidates directly
                    try:
                        for candidate in (result.candidates or []):
                            for part in (candidate.content.parts or []):
                                if hasattr(part, 'text') and part.text:
                                    response_text = part.text
                                    break
                            if response_text:
                                break
                    except (TypeError, IndexError, AttributeError):
                        pass

                if not response_text:
                    response_text = "{}"
                self.total_calls += 1

                # Reset failure counter on success
                self._consecutive_failures = 0

                # Cache
                if self.cache_enabled:
                    cache_key = hashlib.md5(prompt.encode()).hexdigest()
                    self._cache[cache_key] = response_text

                return response_text

            except Exception as e:
                last_error = e
                wait_time = min(2 ** (attempt + 1), 30)
                logger.warning(
                    f"Gemini call failed (attempt {attempt + 1}/{self.max_retries}): {e}. "
                    f"Retrying in {wait_time}s..."
                )
                time.sleep(wait_time)

        # All retries exhausted
        self._consecutive_failures += 1
        self._total_failures += 1
        raise RuntimeError(
            f"All {self.max_retries} Gemini API attempts failed. Last error: {last_error}"
        )

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """Parse JSON from Gemini response, handling various formats.

        Handles:
        - Clean JSON
        - JSON wrapped in markdown code blocks
        - JSON embedded in natural language
        """
        if response is None:
            return {}
        text = response.strip()

        # Remove markdown code blocks
        if "```" in text:
            lines = text.split("\n")
            cleaned = []
            in_block = False
            for line in lines:
                if line.strip().startswith("```"):
                    in_block = not in_block
                    continue
                if in_block or not text.startswith("```"):
                    cleaned.append(line)
            text = "\n".join(cleaned).strip()

        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # Try to extract JSON object
        depth = 0
        start_idx = -1
        for i, ch in enumerate(text):
            if ch == "{":
                if depth == 0:
                    start_idx = i
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and start_idx >= 0:
                    try:
                        return json.loads(text[start_idx : i + 1])
                    except json.JSONDecodeError:
                        start_idx = -1

        logger.error(f"Failed to parse JSON from response: {text[:300]}...")
        raise ValueError("Could not parse valid JSON from Gemini response")

    # ------------------------------------------------------------------ #
    #                        PUBLIC API                                    #
    # ------------------------------------------------------------------ #

    def get_feedback(
        self,
        trajectory_summary: str,
        env_type: str = "cooperative",
        memory_context: str = "",
    ) -> Dict[str, Any]:
        """Get behavioral feedback from Gemini.

        Args:
            trajectory_summary: Natural language summary of recent episodes.
            env_type: Environment type (cooperative / competitive / cooperative_communication).
            memory_context: Known patterns from the memory module.

        Returns:
            Structured feedback dict with keys:
                score (float), confidence (float), mistakes (list),
                suggestions (list), coordination_assessment (dict).
        """
        prompt = get_feedback_prompt(trajectory_summary, env_type, memory_context)
        response = self._call_llm(prompt)
        feedback = self._parse_json_response(response)

        # Ensure required fields
        feedback.setdefault("score", 0.0)
        feedback.setdefault("confidence", 0.5)
        feedback.setdefault("mistakes", [])
        feedback.setdefault("suggestions", [])
        feedback.setdefault(
            "coordination_assessment",
            {"team_cohesion": 0.5, "role_clarity": 0.5, "improvement_direction": "N/A"},
        )

        # Clamp raw score
        raw_score = max(-1.0, min(1.0, float(feedback["score"])))
        feedback["raw_score"] = raw_score

        # === SCORE CALIBRATION ===
        # Instead of using raw absolute score, calibrate relative to history.
        # This ensures "slightly less negative" reads as POSITIVE improvement.
        # Root cause fix: LLM consistently gave -0.5 for normal exploration,
        # which the reward engine treated as punishment every step.
        if self._calibration_enabled and len(self._score_history) >= 3:
            running_mean = sum(self._score_history) / len(self._score_history)
            running_std = max(
                (sum((s - running_mean) ** 2 for s in self._score_history)
                 / len(self._score_history)) ** 0.5,
                0.15,  # Floor std to prevent division by tiny numbers
            )
            calibrated = (raw_score - running_mean) / running_std
            # Scale to [-1, 1] range with soft clamping
            calibrated = max(-1.0, min(1.0, calibrated * 0.5))
            feedback["score"] = calibrated
            logger.debug(
                f"Score calibration: raw={raw_score:.3f}, mean={running_mean:.3f}, "
                f"std={running_std:.3f}, calibrated={calibrated:.3f}"
            )
        else:
            # During warmup: shift raw score toward positive
            # (raw scores average -0.4, so add 0.5 to center around 0.1)
            feedback["score"] = max(-1.0, min(1.0, raw_score + 0.5))

        self._score_history.append(raw_score)
        if len(self._score_history) > self._score_window:
            self._score_history.pop(0)

        feedback["confidence"] = max(0.0, min(1.0, float(feedback["confidence"])))

        return feedback

    def get_coordination(
        self,
        trajectory_summary: str,
        n_agents: int,
        env_type: str,
        action_space_size: int,
    ) -> Dict[str, Any]:
        """Get coordination / role assignment suggestions from Gemini.

        Returns:
            Dict with strategy, role_assignments (including action_bias arrays),
            and coordination_rules.
        """
        prompt = get_coordination_prompt(trajectory_summary, n_agents, env_type, action_space_size)
        response = self._call_llm(prompt)
        result = self._parse_json_response(response)

        result.setdefault("strategy", "")
        result.setdefault("role_assignments", {})
        result.setdefault("coordination_rules", [])

        return result

    def get_reward_analysis(
        self, episode_summaries: str, memory_patterns: str
    ) -> Dict[str, Any]:
        """Get reward weight adjustment recommendations from Gemini.

        Returns:
            Dict with alpha_adjustment, beta_adjustment, reasoning,
            training_phase, and overall_progress.
        """
        prompt = get_analysis_prompt(episode_summaries, memory_patterns)
        response = self._call_llm(prompt)
        result = self._parse_json_response(response)

        result.setdefault("alpha_adjustment", 1.0)
        result.setdefault("beta_adjustment", 1.0)
        result.setdefault("reasoning", "")
        result.setdefault("training_phase", "unknown")
        result.setdefault("overall_progress", 0.5)

        return result

    def get_stats(self) -> Dict[str, Any]:
        """Get engine usage statistics."""
        return {
            "total_calls": self.total_calls,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_failures": self._total_failures,
            "consecutive_failures": self._consecutive_failures,
            "circuit_breaker_trips": self._circuit_breaker_counter,
            "cache_size": len(self._cache),
            "model": self.model_name,
        }

    def clear_cache(self):
        """Clear the response cache."""
        self._cache.clear()
