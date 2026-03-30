class MouseSDK {
  constructor(endpoint) {
    this.endpoint = endpoint;
    this.sid = crypto.randomUUID();
    this.t0 = performance.now();
    this.buf = [];
    this._attach();
    this._timer = setInterval(() => this._flush(), 2000);
    document.addEventListener('visibilitychange', () => {
      if (document.visibilityState === 'hidden') this._flush();
    });
  }

  _attach() {
    const events = ['mousemove', 'mousedown', 'mouseup', 'click', 'wheel', 'mouseleave', 'mouseenter'];
    events.forEach(type => {
      window.addEventListener(type, (e) => this._record(type, e), { passive: true });
    });
    window.addEventListener('scroll', (e) => this._recordScroll(e), { passive: true });
  }

  _record(type, e) {
    const t = Math.round(performance.now() - this.t0);
    const evMap = {
      'mousemove': 'mm',
      'mousedown': 'md',
      'mouseup': 'mu',
      'click': 'cl',
      'wheel': 'wh',
      'mouseleave': 'ml',
      'mouseenter': 'me'
    };
    this.buf.push({
      t,
      ev: evMap[type] || type,
      x: e.clientX,
      y: e.clientY,
      b: e.buttons,
      tgt: e.target ? e.target.tagName : '',
      dx: e.movementX || 0,
      dy: e.movementY || 0
    });
  }

  _recordScroll(e) {
    this.buf.push({
      t: Math.round(performance.now() - this.t0),
      ev: 'sc',
      sx: window.scrollX,
      sy: window.scrollY
    });
  }

  _flush() {
    if (this.buf.length === 0) return;
    const data = JSON.stringify({
      session_id: this.sid,
      events: this.buf.splice(0)
    });
    if (navigator.sendBeacon) {
      navigator.sendBeacon(this.endpoint, data);
    } else {
      fetch(this.endpoint, {
        method: 'POST',
        body: data,
        keepalive: true,
        headers: { 'Content-Type': 'application/json' }
      });
    }
  }
}

if (typeof module !== 'undefined') {
  module.exports = MouseSDK;
} else {
  window.MouseSDK = MouseSDK;
}
