"""Prompt templates for LLM feedback, coordination, and analysis.

Provides structured prompts for different LLM tasks with
environment-specific variants and memory context injection.

Key fix: Environment-specific descriptions replace generic prompts,
giving the LLM actual context about what each environment does.
"""


FEEDBACK_SYSTEM_PROMPT = """You are an expert multi-agent reinforcement learning analyst. 
Your role is to analyze agent behavior trajectories and provide structured feedback 
to improve their learning. You must be precise, actionable, and consistent.

IMPORTANT: Always respond in valid JSON format with the exact schema requested."""


# ── Environment-specific descriptions for richer LLM context ──
ENV_DESCRIPTIONS = {
    "simple_spread_v3": {
        "goal": "3 agents must spread out to cover 3 landmarks. Each agent should reach and stay on a unique landmark.",
        "actions": "5 discrete actions: [0=no-op, 1=move left, 2=move right, 3=move down, 4=move up]",
        "optimal_strategy": (
            "Each agent claims one landmark and moves directly to it. "
            "Agents should avoid collisions and not compete for the same landmark. "
            "Ideal coordination: assign each agent a unique landmark based on proximity."
        ),
        "reward_structure": "Negative distance to nearest uncovered landmark. Penalty for agent collisions.",
        "key_behaviors": "spatial coverage, collision avoidance, landmark assignment",
        "env_type": "cooperative",
    },
    "simple_tag_v3": {
        "goal": "3 slower predator agents must catch 1 faster prey agent. Predators are rewarded for tagging prey.",
        "actions": "5 discrete actions: [0=no-op, 1=move left, 2=move right, 3=move down, 4=move up]",
        "optimal_strategy": (
            "Predators should coordinate a pincer/encirclement movement to corner the prey. "
            "One predator chases while others cut off escape routes. "
            "The prey is faster, so direct pursuit alone will fail."
        ),
        "reward_structure": "Predators: +10 for tagging prey, small penalty for distance. Prey: -10 for being tagged.",
        "key_behaviors": "pursuit coordination, flanking, escape route blocking",
        "env_type": "competitive",
    },
    "simple_reference_v3": {
        "goal": "2 agents must communicate to reach correct target landmarks. Each agent knows the other's target but not its own.",
        "actions": "Discrete actions include movement [0-4] and communication channels. Agents send messages to signal target landmarks.",
        "optimal_strategy": (
            "Each agent must observe which landmark the OTHER agent should go to, "
            "then communicate that information via the communication channel. "
            "Listening agent then moves to the communicated landmark."
        ),
        "reward_structure": "Negative distance of each agent to its (unknown) target landmark.",
        "key_behaviors": "communication accuracy, message interpretation, target signaling",
        "env_type": "cooperative_communication",
    },
}


def _get_env_context(env_type: str) -> str:
    """Get rich environment description for prompt injection.

    Args:
        env_type: Environment type string (e.g., 'cooperative', 'competitive').

    Returns:
        Formatted environment context string.
    """
    # Try to find matching environment description
    for env_name, desc in ENV_DESCRIPTIONS.items():
        if desc["env_type"] == env_type:
            return (
                f"\nENVIRONMENT DETAILS:\n"
                f"  Goal: {desc['goal']}\n"
                f"  Actions: {desc['actions']}\n"
                f"  Reward: {desc['reward_structure']}\n"
                f"  Optimal Strategy: {desc['optimal_strategy']}\n"
                f"  Key Behaviors to Look For: {desc['key_behaviors']}\n"
            )
    return f"\nEnvironment type: {env_type}\n"


def get_env_description(env_name: str) -> dict:
    """Get structured environment description by name.

    Args:
        env_name: PettingZoo environment name.

    Returns:
        Description dict or generic fallback.
    """
    return ENV_DESCRIPTIONS.get(env_name, {
        "goal": "Multi-agent coordination task",
        "actions": "Discrete action space",
        "optimal_strategy": "Agents should coordinate effectively",
        "reward_structure": "Task-specific rewards",
        "key_behaviors": "coordination, efficiency",
        "env_type": "cooperative",
    })


def get_feedback_prompt(summary: str, env_type: str, memory_context: str = "") -> str:
    """Generate feedback analysis prompt with environment-specific context.

    Args:
        summary: Natural language trajectory summary.
        env_type: Environment type (cooperative/competitive).
        memory_context: Previous memory patterns to consider.

    Returns:
        Formatted prompt string.
    """
    memory_section = ""
    if memory_context:
        memory_section = f"""
PREVIOUS KNOWN ISSUES (from memory):
{memory_context}
Consider these known patterns when analyzing. Flag if they persist or are resolved.
"""

    env_context = _get_env_context(env_type)

    return f"""Analyze the following multi-agent reinforcement learning episode data.
{env_context}
{summary}
{memory_section}
Provide your analysis as a JSON object with this exact schema:
{{
    "score": <float from -1.0 to 1.0, RELATIVE improvement trajectory>,
    "confidence": <float from 0.0 to 1.0, how confident you are in this assessment>,
    "mistakes": [
        {{
            "pattern": "<short pattern name, e.g., 'collision', 'idle', 'uncoordinated'>",
            "description": "<detailed description of the mistake>",
            "severity": <float from 0.0 to 1.0>,
            "affected_agents": ["<agent_ids>"]
        }}
    ],
    "suggestions": [
        {{
            "action": "<specific suggested improvement>",
            "target_agents": ["<agent_ids or 'all'>"],
            "priority": "<high/medium/low>"
        }}
    ],
    "coordination_assessment": {{
        "team_cohesion": <float from 0.0 to 1.0>,
        "role_clarity": <float from 0.0 to 1.0>,
        "improvement_direction": "<brief description>"
    }}
}}

CRITICAL SCORING RULES — Score based on IMPROVEMENT TRAJECTORY, not absolute performance:
- Score 0.0 to 0.3: Agents are performing at EXPECTED level for their training stage. Random
  exploration early on is NORMAL and should score near 0.1-0.2, NOT negative.
- Score 0.3 to 1.0: Agents show CLEAR improvement — better coordination, fewer collisions,
  moving toward goals more efficiently than before.
- Score -0.3 to 0.0: Agents are STAGNATING — no improvement over previous episodes despite
  having received feedback. Use this sparingly.
- Score -1.0 to -0.3: Agents are REGRESSING — actively getting worse, losing previously
  learned behaviors, or making NEW mistakes. This should be RARE.

IMPORTANT: In early training (first 30% of episodes), agents WILL be suboptimal. This is
EXPECTED and NORMAL. Score early-training random exploration at 0.0 to 0.2 (neutral-positive).
A score of -0.5 or lower should ONLY be given when agents are clearly regressing from a
previously achieved performance level. If you are unsure, default to 0.1 (slightly positive)."""


def get_coordination_prompt(summary: str, n_agents: int, env_type: str, action_space_size: int) -> str:
    """Generate coordination/role assignment prompt with environment-specific guidance.

    Args:
        summary: Current trajectory summary.
        n_agents: Number of agents.
        env_type: Environment type.
        action_space_size: Size of discrete action space.

    Returns:
        Formatted prompt string.
    """
    env_context = _get_env_context(env_type)

    return f"""Based on the following multi-agent episode data, suggest optimal role assignments 
and coordination strategies for {n_agents} agents.
{env_context}
{summary}

Each agent has {action_space_size} possible discrete actions:
  0 = no-op (stay still)
  1 = move left (-x direction)
  2 = move right (+x direction)
  3 = move down (-y direction)
  4 = move up (+y direction)

Provide your response as a JSON object:
{{
    "strategy": "<overall coordination strategy specific to this environment>",
    "role_assignments": {{
        "agent_0": {{
            "role": "<role name based on environment goals, e.g., 'landmark_0_claimer', 'left_flanker', 'signal_sender'>",
            "priority_actions": [<list of 2-3 action indices (integers 0 to {action_space_size - 1}) the agent should favor>],
            "bias_strength": <float between 0.1 and 0.3>,
            "description": "<what this agent should focus on, specific to the environment>"
        }},
        "agent_1": {{
            "role": "<role name>",
            "priority_actions": [<list of 2-3 action indices to favor>],
            "bias_strength": <float between 0.1 and 0.3>,
            "description": "<focus area>"
        }}
    }},
    "coordination_rules": [
        "<rule 1: must be specific to this environment's goal>",
        "<rule 2: must reference specific actions or positions>"
    ]
}}

IMPORTANT: 
- Role names and descriptions must be SPECIFIC to this environment (not generic like 'explorer').
- priority_actions should contain only 2-3 indices — fewer is better for focused behavior.
- bias_strength should be LOW (0.1-0.2) in early training, slightly higher (0.2-0.3) later.
- Each agent should have DIFFERENT priority_actions to encourage role differentiation."""


def get_analysis_prompt(episode_summaries: str, memory_patterns: str) -> str:
    """Generate meta-analysis prompt for reward weight adjustment.

    Args:
        episode_summaries: Summary of recent episodes.
        memory_patterns: Current memory patterns.

    Returns:
        Formatted prompt string.
    """
    return f"""Analyze the training progress and recommend reward weight adjustments.

RECENT PERFORMANCE:
{episode_summaries}

KNOWN PATTERNS IN MEMORY:
{memory_patterns}

Provide your response as a JSON object:
{{
    "alpha_adjustment": <float multiplier for LLM score weight, 0.9 to 1.0 to DECREASE (recommended), 1.0 to keep same>,
    "beta_adjustment": <float multiplier for memory penalty weight, 0.9 to 1.1>,
    "reasoning": "<explanation of why these adjustments are recommended>",
    "training_phase": "<early/middle/late/converged>",
    "overall_progress": <float from 0.0 to 1.0>
}}

IMPORTANT: Alpha should generally DECREASE over time (multiply by 0.95-0.99) to let the
learned policy take over from LLM guidance. Only increase alpha if the agent is clearly
stagnating AND the LLM feedback has been consistently helpful."""
