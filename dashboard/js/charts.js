/**
 * MARLF Dashboard — Chart Engine
 * Custom canvas chart renderer (no external deps)
 */

class ChartEngine {
    constructor(canvas) {
        this.canvas = canvas;
        this.ctx = canvas.getContext('2d');
        this.data = [];
        this.maxPoints = 500;
        this.animFrame = null;
    }

    resize() {
        const wrap = this.canvas.parentElement;
        const dpr = window.devicePixelRatio || 1;
        this.canvas.width = wrap.clientWidth * dpr;
        this.canvas.height = wrap.clientHeight * dpr;
        this.canvas.style.width = wrap.clientWidth + 'px';
        this.canvas.style.height = wrap.clientHeight + 'px';
        this.ctx.scale(dpr, dpr);
        this.w = wrap.clientWidth;
        this.h = wrap.clientHeight;
    }

    push(value) {
        this.data.push(value);
        if (this.data.length > this.maxPoints) this.data.shift();
    }

    setData(arr) {
        this.data = arr.slice(-this.maxPoints);
    }

    render(options = {}) {
        const {
            color = '#6366f1',
            fillColor = null,
            lineWidth = 2,
            showGrid = true,
            showLabels = true,
            showDots = false,
            smooth = true,
            yMin = null,
            yMax = null,
            label = '',
        } = options;

        this.resize();
        const { ctx, w, h, data } = this;
        const pad = { top: 15, right: 15, bottom: 30, left: showLabels ? 55 : 15 };
        const cw = w - pad.left - pad.right;
        const ch = h - pad.top - pad.bottom;

        ctx.clearRect(0, 0, w, h);

        if (data.length < 2) {
            ctx.fillStyle = '#64748b';
            ctx.font = '13px Inter, sans-serif';
            ctx.textAlign = 'center';
            ctx.fillText('Waiting for data...', w / 2, h / 2);
            return;
        }

        const minVal = yMin !== null ? yMin : Math.min(...data);
        const maxVal = yMax !== null ? yMax : Math.max(...data);
        const range = maxVal - minVal || 1;

        const toX = (i) => pad.left + (i / (data.length - 1)) * cw;
        const toY = (v) => pad.top + ch - ((v - minVal) / range) * ch;

        // Grid
        if (showGrid) {
            ctx.strokeStyle = '#1e293b';
            ctx.lineWidth = 1;
            const gridLines = 5;
            for (let i = 0; i <= gridLines; i++) {
                const y = pad.top + (i / gridLines) * ch;
                ctx.beginPath();
                ctx.moveTo(pad.left, y);
                ctx.lineTo(w - pad.right, y);
                ctx.stroke();
            }
        }

        // Y-axis labels
        if (showLabels) {
            ctx.fillStyle = '#64748b';
            ctx.font = '10px JetBrains Mono, monospace';
            ctx.textAlign = 'right';
            const gridLines = 5;
            for (let i = 0; i <= gridLines; i++) {
                const val = maxVal - (i / gridLines) * range;
                const y = pad.top + (i / gridLines) * ch;
                ctx.fillText(val.toFixed(2), pad.left - 8, y + 3);
            }
        }

        // X-axis labels
        if (showLabels && data.length > 10) {
            ctx.fillStyle = '#64748b';
            ctx.font = '10px JetBrains Mono, monospace';
            ctx.textAlign = 'center';
            const steps = Math.min(5, data.length - 1);
            for (let i = 0; i <= steps; i++) {
                const idx = Math.floor((i / steps) * (data.length - 1));
                const x = toX(idx);
                ctx.fillText(idx.toString(), x, h - 8);
            }
        }

        // Line path
        ctx.beginPath();
        ctx.strokeStyle = color;
        ctx.lineWidth = lineWidth;
        ctx.lineJoin = 'round';
        ctx.lineCap = 'round';

        if (smooth && data.length > 3) {
            ctx.moveTo(toX(0), toY(data[0]));
            for (let i = 1; i < data.length - 1; i++) {
                const xc = (toX(i) + toX(i + 1)) / 2;
                const yc = (toY(data[i]) + toY(data[i + 1])) / 2;
                ctx.quadraticCurveTo(toX(i), toY(data[i]), xc, yc);
            }
            ctx.lineTo(toX(data.length - 1), toY(data[data.length - 1]));
        } else {
            data.forEach((v, i) => {
                if (i === 0) ctx.moveTo(toX(i), toY(v));
                else ctx.lineTo(toX(i), toY(v));
            });
        }
        ctx.stroke();

        // Fill gradient
        const fc = fillColor || color;
        const gradient = ctx.createLinearGradient(0, pad.top, 0, pad.top + ch);
        gradient.addColorStop(0, this._hexToRGBA(fc, 0.25));
        gradient.addColorStop(1, this._hexToRGBA(fc, 0.0));

        ctx.lineTo(toX(data.length - 1), pad.top + ch);
        ctx.lineTo(toX(0), pad.top + ch);
        ctx.closePath();
        ctx.fillStyle = gradient;
        ctx.fill();

        // Current value marker
        if (data.length > 0) {
            const lastIdx = data.length - 1;
            const lx = toX(lastIdx);
            const ly = toY(data[lastIdx]);

            // Outer glow
            ctx.beginPath();
            ctx.arc(lx, ly, 6, 0, Math.PI * 2);
            ctx.fillStyle = this._hexToRGBA(color, 0.3);
            ctx.fill();

            // Inner dot
            ctx.beginPath();
            ctx.arc(lx, ly, 3, 0, Math.PI * 2);
            ctx.fillStyle = color;
            ctx.fill();
        }
    }

    renderMulti(datasets, options = {}) {
        this.resize();
        const { ctx, w, h } = this;
        const pad = { top: 15, right: 15, bottom: 30, left: 55 };
        const cw = w - pad.left - pad.right;
        const ch = h - pad.top - pad.bottom;

        ctx.clearRect(0, 0, w, h);

        // Find global min/max
        let globalMin = Infinity, globalMax = -Infinity;
        datasets.forEach(ds => {
            if (ds.data.length === 0) return;
            globalMin = Math.min(globalMin, ...ds.data);
            globalMax = Math.max(globalMax, ...ds.data);
        });
        if (globalMin === Infinity) { globalMin = 0; globalMax = 1; }
        const range = globalMax - globalMin || 1;

        const toX = (i, len) => pad.left + (i / (len - 1)) * cw;
        const toY = (v) => pad.top + ch - ((v - globalMin) / range) * ch;

        // Grid
        ctx.strokeStyle = '#1e293b';
        ctx.lineWidth = 1;
        for (let i = 0; i <= 5; i++) {
            const y = pad.top + (i / 5) * ch;
            ctx.beginPath(); ctx.moveTo(pad.left, y); ctx.lineTo(w - pad.right, y); ctx.stroke();
            ctx.fillStyle = '#64748b';
            ctx.font = '10px JetBrains Mono, monospace';
            ctx.textAlign = 'right';
            const val = globalMax - (i / 5) * range;
            ctx.fillText(val.toFixed(3), pad.left - 8, y + 3);
        }

        // Draw each dataset
        datasets.forEach(ds => {
            if (ds.data.length < 2) return;
            ctx.beginPath();
            ctx.strokeStyle = ds.color;
            ctx.lineWidth = ds.lineWidth || 2;
            ctx.lineJoin = 'round';

            ds.data.forEach((v, i) => {
                const x = toX(i, ds.data.length);
                const y = toY(v);
                if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
            });
            ctx.stroke();
        });
    }

    _hexToRGBA(hex, alpha) {
        if (hex.startsWith('rgba') || hex.startsWith('rgb')) return hex.replace(/[\d.]+\)$/, alpha + ')');
        const r = parseInt(hex.slice(1, 3), 16);
        const g = parseInt(hex.slice(3, 5), 16);
        const b = parseInt(hex.slice(5, 7), 16);
        return `rgba(${r},${g},${b},${alpha})`;
    }
}

// Export
window.ChartEngine = ChartEngine;
