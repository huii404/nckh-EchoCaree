(function (root) {
  // Count a walking sequence only after three regularly spaced acceleration peaks.
  class PhoneStepDetector {
    constructor() { this.reset(); }
    reset() { this.baseline = null; this.filtered = 0; this.lastTime = null; this.armed = true; this.lastPeak = null; this.pending = 0; this.walking = false; }
    update(magnitude, now) {
      if (!Number.isFinite(magnitude) || !Number.isFinite(now)) return 0;
      if (this.lastTime !== null && (now <= this.lastTime || now - this.lastTime > 1500)) this.reset();
      const dt = this.lastTime === null ? 0 : Math.min((now - this.lastTime) / 1000, 0.2);
      this.lastTime = now;
      if (this.baseline === null) { this.baseline = magnitude; return 0; }
      this.baseline += (1 - Math.exp(-dt / 0.8)) * (magnitude - this.baseline);
      const delta = magnitude - this.baseline;
      this.filtered += (1 - Math.exp(-dt / 0.08)) * (delta - this.filtered);
      if (this.lastPeak !== null && now - this.lastPeak > 1500) { this.pending = 0; this.walking = false; this.lastPeak = null; }
      if (this.filtered < 0.12) this.armed = true;
      if (!this.armed || this.filtered < 0.9) return 0;
      this.armed = false;
      const interval = this.lastPeak === null ? null : now - this.lastPeak;
      if (interval !== null && interval < 350) return 0;
      if (interval === null || interval > 1500) { this.pending = 1; this.walking = false; }
      else this.pending++;
      this.lastPeak = now;
      if (this.walking) return 1;
      if (this.pending >= 3) { this.walking = true; const count = this.pending; this.pending = 0; return count; }
      return 0;
    }
  }
  root.PhoneStepDetector = PhoneStepDetector;
  if (typeof module !== 'undefined') module.exports = PhoneStepDetector;
})(typeof window !== 'undefined' ? window : globalThis);
