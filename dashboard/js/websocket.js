/**
 * MARLF Dashboard — WebSocket Manager
 */

class WSManager {
    constructor(onMessage, onStatus) {
        this.ws = null;
        this.onMessage = onMessage;
        this.onStatus = onStatus;
        this.reconnectDelay = 2000;
        this.maxReconnect = 20;
        this.attempts = 0;
        this.connected = false;
    }

    connect() {
        const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:';
        const url = `${protocol}//${location.host}/ws`;

        try {
            this.ws = new WebSocket(url);

            this.ws.onopen = () => {
                this.connected = true;
                this.attempts = 0;
                this.onStatus('connected');
                console.log('[WS] Connected');
            };

            this.ws.onmessage = (event) => {
                try {
                    const data = JSON.parse(event.data);
                    this.onMessage(data);
                } catch (e) {
                    console.warn('[WS] Parse error:', e);
                }
            };

            this.ws.onclose = () => {
                this.connected = false;
                this.onStatus('disconnected');
                this._reconnect();
            };

            this.ws.onerror = () => {
                this.onStatus('error');
            };
        } catch (e) {
            this.onStatus('error');
            this._reconnect();
        }
    }

    _reconnect() {
        if (this.attempts >= this.maxReconnect) {
            this.onStatus('failed');
            return;
        }
        this.attempts++;
        const delay = this.reconnectDelay * Math.min(this.attempts, 5);
        setTimeout(() => this.connect(), delay);
    }

    send(data) {
        if (this.ws && this.ws.readyState === WebSocket.OPEN) {
            this.ws.send(JSON.stringify(data));
        }
    }

    disconnect() {
        if (this.ws) this.ws.close();
    }
}

window.WSManager = WSManager;
