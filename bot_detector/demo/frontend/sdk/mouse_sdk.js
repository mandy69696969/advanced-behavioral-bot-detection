/**
 * Mouse-Based Bot Detection SDK
 * Enhanced with Fingerprinting & Multi-Signal Intelligence
 */
class MouseSDK {
    constructor(endpoint, apiKey) {
        this.endpoint = endpoint;
        this.apiKey = apiKey;
        this.events = [];
        this.sessionId = this._generateUUID();
        this.startTime = Date.now();
        this.isRecording = false;
        
        this.fingerprint = this._getFingerprint();
        this._boundMouseMove = this._onMouseMove.bind(this);
        this._boundMouseDown = this._onMouseDown.bind(this);
        this._boundMouseUp = this._onMouseUp.bind(this);
    }

    _generateUUID() {
        return 'xxxxxxxx-xxxx-4xxx-yxxx-xxxxxxxxxxxx'.replace(/[xy]/g, function(c) {
            var r = Math.random() * 16 | 0, v = c == 'x' ? r : (r & 0x3 | 0x8);
            return v.toString(16);
        });
    }

    _getFingerprint() {
        return {
            screen_w: window.screen.width,
            screen_h: window.screen.height,
            ua: navigator.userAgent,
            tz: Intl.DateTimeFormat().resolvedOptions().timeZone,
            lang: navigator.language,
            cores: navigator.hardwareConcurrency || 0,
            mem: navigator.deviceMemory || 0,
            touch: 'ontouchstart' in window,
            re_rate: 60 // Default, can be refined
        };
    }

    start() {
        if (this.isRecording) return;
        this.isRecording = true;
        this.events = [];
        this.startTime = Date.now();
        
        window.addEventListener('mousemove', this._boundMouseMove);
        window.addEventListener('mousedown', this._boundMouseDown);
        window.addEventListener('mouseup', this._boundMouseUp);
        
        console.log(`[SDK] Started recording session: ${this.sessionId}`);
    }

    stop() {
        this.isRecording = false;
        window.removeEventListener('mousemove', this._boundMouseMove);
        window.removeEventListener('mousedown', this._boundMouseDown);
        window.removeEventListener('mouseup', this._boundMouseUp);
        console.log(`[SDK] Stopped recording.`);
    }

    _onMouseMove(e) {
        this._record('mm', e);
    }

    _onMouseDown(e) {
        this._record('md', e);
    }

    _onMouseUp(e) {
        this._record('mu', e);
    }

    _record(type, e) {
        if (!this.isRecording) return;
        
        this.events.push({
            t: Date.now() - this.startTime,
            ev: type,
            x: e.clientX,
            y: e.clientY,
            b: e.buttons,
            tgt: e.target.tagName
        });
    }

    async submit(targetX = 0, targetY = 0) {
        const payload = {
            session_id: this.sessionId,
            events: this.events,
            target_x: targetX,
            target_y: targetY,
            fingerprint: this.fingerprint,
            metadata: {
                url: window.location.href,
                referrer: document.referrer,
                timestamp: Date.now()
            }
        };

        try {
            const response = await fetch(this.endpoint, {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                    'x-api-key': this.apiKey
                },
                body: JSON.stringify(payload)
            });
            return await response.json();
        } catch (err) {
            console.error('[SDK] Submission failed:', err);
            return null;
        }
    }
}

// Export for demo
if (typeof module !== 'undefined') {
    module.exports = MouseSDK;
}
