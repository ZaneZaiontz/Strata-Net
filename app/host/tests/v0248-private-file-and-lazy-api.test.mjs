import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { mkdtempSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { makePrivate, makePrivateDir } from '../server/private-file.mjs';
import { assertPrivate } from './helpers/assert-private.mjs';
import { lazyModelEntries } from '../server/native-models.mjs';

test('#12518 makePrivateDir and makePrivate degrade gracefully when Windows HIPS blocks icacls.exe', () => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-priv-'));
  const file = join(dir, 'chat.db');
  writeFileSync(file, 'ok');
  const blockedExec = () => {
    const err = new Error('Command failed: icacls.exe');
    err.status = 4294967295;
    throw err;
  };
  try {
    assert.doesNotThrow(() => makePrivateDir(dir, { platform: 'win32', exec: blockedExec }));
    assert.doesNotThrow(() => makePrivate(file, { platform: 'win32', exec: blockedExec }));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});

test('a file whose rights are its own and not inherited is limited to its owner too', { skip: process.platform !== 'win32' && 'NTFS rights' }, t => {
  const dir = mkdtempSync(join(tmpdir(), 'strata-priv-')), file = join(dir, 'keys.json');
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  writeFileSync(file, 'ok');
  execFileSync('icacls.exe', [file, '/inheritance:r', '/grant', '*S-1-5-11:(M)', '*S-1-5-18:F', '*S-1-5-32-544:F'], { windowsHide: true });
  makePrivate(file);
  assertPrivate(file);
});

test('#12568 lazyModelEntries exposes unloaded lazy_load models without duplicating live instances', () => {
  const rows = lazyModelEntries([
    { model: 'qwen4-35b-a3b-compact', apiModelId: 'qwen4-35b-a3b-compact', label: 'Qwen4 Compact', context: 65536, vision: true, aliases: ['qwen4'] },
    { model: 'loaded-one', apiModelId: 'loaded-one', label: 'Loaded', context: 32768, vision: false, aliases: [] },
  ], new Set(['loaded-one']));
  assert.equal(rows.length, 2);
  assert.equal(rows[0].id, 'qwen4-35b-a3b-compact');
  assert.equal(rows[0].status.value, 'unloaded');
  assert.equal(rows[0].status.lazy_load, true);
  assert.equal(rows[0].context_length, 65536);
  assert.deepEqual(rows[0].architecture.input_modalities, ['text', 'image']);
  assert.equal(rows[1].id, 'qwen4');
  assert.equal(rows[1].alias_of, 'qwen4-35b-a3b-compact');
});
