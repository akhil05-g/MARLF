/**
 * MARLF Dashboard — Main Application Controller
 */

class MARLFDashboard {
    constructor() {
        // Charts
        this.rewardChart = new ChartEngine(document.getElementById('rewardCanvas'));
        this.alphaChart = new ChartEngine(document.getElementById('alphaCanvas'));
        this.betaChart = new ChartEngine(document.getElementById('betaCanvas'));
        this.penaltyChart = new ChartEngine(document.getElementById('penaltyCanvas'));

        // Data stores
        this.rewardHistory = [];
        this.alphaHistory = [];
        this.betaHistory = [];
        this.penaltyHistory = [];
        this.memoryPatterns = [];
        this.llmFeedbackLog = [];
        this.startTime = null;
        this.prevReward = null;

        // Navigation
        this._initNav();

        // WebSocket
        this.ws = new WSManager(
            (data) => this._onData(data),
            (status) => this._onStatus(status),
        );
        this.ws.connect();

        // Polling fallback
        this._pollInterval = setInterval(() => this._poll(), 3000);

        // Resize charts
        window.addEventListener('resize', () => this._renderCharts());

        // Timer
        this._timerInterval = setInterval(() => this._updateTimer(), 1000);
    }

    // === Navigation ===
    _initNav() {
        document.querySelectorAll('.nav-btn').forEach(btn => {
            btn.addEventListener('click', () => {
                const page = btn.dataset.page;
                if (!page) return;
                document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
                btn.classList.add('active');
                document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
                const target = document.getElementById(`page-${page}`);
                if (target) target.classList.add('active');
            });
        });
    }

    // === Data Handling ===
    _onData(data) {
        if (data.type === 'training_update') {
            this._handleTrainingUpdate(data);
        } else if (data.type === 'llm_feedback') {
            this._handleLLMFeedback(data);
        } else if (data.type === 'memory_update') {
            this._handleMemoryUpdate(data);
        } else {
            // Generic update
            this._handleTrainingUpdate(data);
        }
    }

    _handleTrainingUpdate(data) {
        if (!this.startTime) this.startTime = Date.now();

        // Update metrics
        if (data.episode !== undefined) this._setMetric('episode', data.episode);
        if (data.global_step !== undefined) this._setMetric('timesteps', this._formatNumber(data.global_step));

        if (data.reward !== undefined) {
            const delta = this.prevReward !== null ? data.reward - this.prevReward : 0;
            this._setMetric('reward', data.reward.toFixed(3));
            this._setDelta('reward-delta', delta);
            this.prevReward = data.reward;
            this.rewardHistory.push(data.reward);
        }

        if (data.alpha !== undefined) {
            this._setMetric('alpha', data.alpha.toFixed(4));
            this.alphaHistory.push(data.alpha);
        }

        if (data.beta !== undefined) {
            this._setMetric('beta', data.beta.toFixed(4));
            this.betaHistory.push(data.beta);
        }

        if (data.memory_penalty !== undefined) {
            this._setMetric('penalty', data.memory_penalty.toFixed(3));
            this.penaltyHistory.push(data.memory_penalty);
        }

        if (data.memory_patterns !== undefined) this._setMetric('mem-count', data.memory_patterns);
        if (data.llm_calls !== undefined) this._setMetric('llm-calls', data.llm_calls);

        if (data.status) {
            this._setMetric('train-status', data.status.toUpperCase());
        }

        this._renderCharts();
    }

    _handleLLMFeedback(data) {
        this.llmFeedbackLog.unshift(data);
        if (this.llmFeedbackLog.length > 50) this.llmFeedbackLog.pop();
        this._renderLLMFeed();
    }

    _handleMemoryUpdate(data) {
        if (data.patterns) {
            this.memoryPatterns = data.patterns;
            this._renderMemory();
        }
    }

    // === Rendering ===
    _renderCharts() {
        this.rewardChart.setData(this.rewardHistory);
        this.rewardChart.render({ color: '#10b981', label: 'Reward' });

        this.alphaChart.setData(this.alphaHistory);
        this.alphaChart.render({ color: '#6366f1', label: 'α' });

        this.betaChart.setData(this.betaHistory);
        this.betaChart.render({ color: '#f59e0b', label: 'β' });

        this.penaltyChart.setData(this.penaltyHistory);
        this.penaltyChart.render({ color: '#ef4444', label: 'Penalty' });
    }

    _renderMemory() {
        const list = document.getElementById('pattern-list');
        if (!list) return;

        if (this.memoryPatterns.length === 0) {
            list.innerHTML = `
                <div class="empty-state">
                    <div class="empty-state-icon">🧠</div>
                    <div class="empty-state-text">No memory patterns detected yet</div>
                </div>`;
            return;
        }

        const badge = document.getElementById('mem-badge');
        if (badge) badge.textContent = this.memoryPatterns.length;

        list.innerHTML = this.memoryPatterns.map(p => {
            const sev = p.severity || 0;
            const sevClass = sev < 0.3 ? 'low' : sev < 0.7 ? 'mid' : 'high';
            const trend = p.trend || 'new';
            return `
                <li class="pattern-item">
                    <div>
                        <div class="pattern-name">${this._escapeHtml(p.pattern)}</div>
                        <div class="pattern-desc">${this._escapeHtml(p.description || '')}</div>
                    </div>
                    <span class="freq-badge">×${p.frequency || 1}</span>
                    <div class="severity-bar">
                        <div class="severity-fill ${sevClass}" style="width: ${sev * 100}%"></div>
                    </div>
                    <span class="trend-tag ${trend}">${trend}</span>
                </li>`;
        }).join('');
    }

    _renderLLMFeed() {
        const feed = document.getElementById('llm-feed');
        if (!feed) return;

        if (this.llmFeedbackLog.length === 0) {
            feed.innerHTML = `
                <div class="empty-state">
                    <div class="empty-state-icon">🤖</div>
                    <div class="empty-state-text">No LLM feedback received yet</div>
                </div>`;
            return;
        }

        feed.innerHTML = this.llmFeedbackLog.map(fb => {
            const score = fb.score || 0;
            const scoreClass = score >= 0 ? 'positive' : 'negative';
            const conf = fb.confidence || 0;
            const ep = fb.episode || '?';
            const mistakes = fb.mistakes || [];

            let mistakeHtml = '';
            if (mistakes.length > 0) {
                mistakeHtml = '<div style="margin-top: 0.4rem">' +
                    mistakes.map(m => `<span class="trend-tag ${m.severity > 0.5 ? 'increasing' : 'stable'}" style="margin-right: 0.3rem">${this._escapeHtml(m.pattern)}</span>`).join('') +
                    '</div>';
            }

            return `
                <div class="llm-entry">
                    <div class="llm-meta">
                        <span>EP ${ep}</span>
                        <span class="llm-score ${scoreClass}">Score: ${score.toFixed(2)}</span>
                        <span>Confidence: ${(conf * 100).toFixed(0)}%</span>
                        ${fb.was_filtered ? '<span class="trend-tag stable">filtered</span>' : ''}
                    </div>
                    <div class="llm-text">${this._escapeHtml(fb.summary || 'No summary provided')}</div>
                    ${mistakeHtml}
                </div>`;
        }).join('');
    }

    // === Helpers ===
    _setMetric(id, value) {
        const el = document.getElementById(id);
        if (el) el.textContent = value;
    }

    _setDelta(id, value) {
        const el = document.getElementById(id);
        if (!el) return;
        if (value > 0.001) {
            el.className = 'metric-delta up';
            el.textContent = `▲ +${value.toFixed(3)}`;
        } else if (value < -0.001) {
            el.className = 'metric-delta down';
            el.textContent = `▼ ${value.toFixed(3)}`;
        } else {
            el.className = 'metric-delta neutral';
            el.textContent = '— stable';
        }
    }

    _formatNumber(n) {
        if (n >= 1e6) return (n / 1e6).toFixed(2) + 'M';
        if (n >= 1e3) return (n / 1e3).toFixed(1) + 'K';
        return n.toString();
    }

    _updateTimer() {
        if (!this.startTime) return;
        const elapsed = Math.floor((Date.now() - this.startTime) / 1000);
        const h = Math.floor(elapsed / 3600);
        const m = Math.floor((elapsed % 3600) / 60);
        const s = elapsed % 60;
        const el = document.getElementById('timer');
        if (el) el.textContent = `${h.toString().padStart(2, '0')}:${m.toString().padStart(2, '0')}:${s.toString().padStart(2, '0')}`;
    }

    _escapeHtml(str) {
        const div = document.createElement('div');
        div.textContent = str;
        return div.innerHTML;
    }

    // === Status ===
    _onStatus(status) {
        const dot = document.getElementById('status-dot');
        const text = document.getElementById('status-text');
        if (!dot || !text) return;

        dot.className = 'status-dot';
        if (status === 'connected') {
            dot.classList.add('connected');
            text.textContent = 'Connected';
        } else if (status === 'disconnected') {
            text.textContent = 'Reconnecting...';
        } else if (status === 'error') {
            text.textContent = 'Connection Error';
        } else {
            text.textContent = 'Offline';
        }
    }

    // === Polling Fallback ===
    async _poll() {
        try {
            const res = await fetch('/api/status');
            if (res.ok) {
                const data = await res.json();
                this._onData(data);
            }
        } catch (e) { /* silent */ }
    }
}

// Boot
document.addEventListener('DOMContentLoaded', () => {
    window.app = new MARLFDashboard();
});
