const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const elements = new Map();
const element = id => { if (!elements.has(id)) elements.set(id, {hidden: false, getContext() {}, className: ''}); return elements.get(id); };
const requests = [], spoken = [];
class Audio {
  constructor(url) { this.url = url; this.handlers = {}; }
  addEventListener(name, fn) { this.handlers[name] = fn; }
  play() { spoken.push(decodeURIComponent(this.url.split('text=')[1])); this.handlers.playing(); this.handlers.ended(); return Promise.resolve(); }
  pause() {} load() {} removeAttribute() {}
}
const ctx = vm.createContext({document: {getElementById: element, createElement: () => ({getContext() {}}), addEventListener() {}, hidden: false},
  window: {}, Audio, setTimeout, clearTimeout,
  fetch: async path => { requests.push(path); return {ok: true, text: async () => JSON.stringify({cancelled:true, search_id:'s1'})}; }});
vm.runInContext(fs.readFileSync('web/app.js', 'utf8').replace(/\binitialize\(\);\s*$/, ''), ctx);
async function main() {
  vm.runInContext("state.voiceBusy = true; renderSearch({search_id:'s1',target:'người',guidance:{state:'found',message:'Đã tìm thấy người'}})", ctx);
  assert.equal(requests.length, 0);
  vm.runInContext('state.voiceBusy = false; renderSearch(state.pendingSearch)', ctx);
  await new Promise(setImmediate);
  assert.deepEqual(requests, ['/api/v1/voice/cancel?search_id=s1']);
  assert.deepEqual(spoken, ['Đã tìm thấy người']);
  vm.runInContext("renderSearch({search_id:'s1',target:'người',guidance:{state:'found',message:'Đã tìm thấy người'}})", ctx);
  assert.equal(requests.length, 1);
  assert.equal(vm.runInContext('state.searchTarget', ctx), '');
  console.log('PASS: deferred found announcement and one-time search completion');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
