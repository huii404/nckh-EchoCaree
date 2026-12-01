(function (root) {
  class SearchFeedback {
    constructor() { this.reset(); }
    reset() { this.key = null; this.lastAt = -Infinity; this.pending = null; }
    shouldSpeak(message, now, busy) {
      if (!message.text) return false;
      const key = `${message.status || 'UNKNOWN'}:${message.direction || ''}`;
      if (busy) {
        // Keep only the newest direction while TTS or voice recognition is occupying the audio channel.
        this.pending = { key, message };
        return false;
      }
      if (now - this.lastAt < 2200) {
        this.pending = { key, message };
        return false;
      }
      if (key === this.key && now - this.lastAt < 8000) {
        this.pending = null;
        return false;
      }
      this.pending = null;
      this.key = key;
      this.lastAt = now;
      return true;
    }
    takePending(now) {
      if (!this.pending || now - this.lastAt < 2200) return null;
      const pending = this.pending.message;
      const key = this.pending.key;
      this.pending = null;
      if (key === this.key && now - this.lastAt < 8000) return null;
      this.key = key;
      this.lastAt = now;
      return pending;
    }
  }
  root.SearchFeedback = SearchFeedback;
  if (typeof module !== 'undefined') module.exports = SearchFeedback;
})(typeof window !== 'undefined' ? window : globalThis);
