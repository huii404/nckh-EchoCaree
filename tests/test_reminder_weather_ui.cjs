const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function node() {
  return {children: [], hidden: false, getContext() {}, append(...items) { this.children.push(...items); },
    replaceChildren(...items) { this.children = items; }};
}
const elements = new Map();
const getElement = id => { if (!elements.has(id)) elements.set(id, node()); return elements.get(id); };
const paths = [];
const context = vm.createContext({
  document: {getElementById: getElement, createElement: node, addEventListener() {}},
  window: {}, setTimeout, clearTimeout,
  navigator: {geolocation: {getCurrentPosition(resolve) { resolve({coords: {latitude: 16.05, longitude: 108.2, accuracy: 120}}); }}},
  fetch: async path => {
    paths.push(path);
    const data = path.includes('reminders') ? {items: [{id: 3, title: 'nghỉ', due_at: 2200000000, status: 'pending', daily: 1}]} : {
      configured: true, location: 'Tên cũ', fetched_at: '2026-12-04T09:00:00Z', current: {temperature_2m: 26, apparent_temperature: 31, relative_humidity_2m: 83, weather_code: 2},
      daily: {time: ['2026-12-04'], weather_code: [2], temperature_2m_min: [24], temperature_2m_max: [28], precipitation_probability_max: [20]},
    };
    return {ok: true, text: async () => JSON.stringify(data)};
  },
});
vm.runInContext(fs.readFileSync('web/app.js', 'utf8').replace(/\binitialize\(\);\s*$/, ''), context);
async function main() {
  await vm.runInContext('refreshReminders()', context);
  const row = getElement('habitReminders').children[0];
  assert.equal(row.children[0].children[0].textContent, 'nghỉ');
  assert.match(row.children[0].children[1].textContent, /Số 3.*Hằng ngày/);
  assert.equal(row.children[2].textContent, 'Đang chờ');
  await vm.runInContext('refreshWeather()', context);
  assert.ok(paths.some(path => path.startsWith('/api/v1/weather/current?latitude=16.05&longitude=108.2')));
  assert.equal(getElement('weatherLocationTitle').textContent, 'Vị trí hiện tại (ước tính)');
  assert.match(getElement('weatherStatus').textContent, /120 m/);
  console.log('PASS: reminder layout and current weather location');
}
main().catch(error => { console.error(error); process.exitCode = 1; });
