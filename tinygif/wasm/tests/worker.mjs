// Test transport only. Applications own their Worker protocol and cancellation UI.
import init, { compressExact, compressLossy, getLimits } from '../pkg/tinygif_wasm.js';

try {
  const { memory } = await init();
  self.postMessage({ type: 'ready', limits: getLimits(), shared: !(memory.buffer instanceof ArrayBuffer) });
  self.onmessage = ({ data: { id, bytes, mode, target } }) => {
    self.postMessage({ type: 'started', id });
    try {
      const result = mode === 'exact' ? compressExact(bytes) : compressLossy(bytes, target);
      self.postMessage({ type: 'result', id, result, memoryBytes: memory.buffer.byteLength }, [result.bytes.buffer]);
    } catch (error) {
      self.postMessage({ type: 'error', id, error: { name: error.name, code: error.code, message: error.message } });
    }
  };
} catch (error) {
  self.postMessage({ type: 'fatal', error: String(error) });
}
