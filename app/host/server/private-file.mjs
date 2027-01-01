/** Owner-only files. POSIX: mode 0600. Windows: a protected ACL naming only the current user (NTFS has no mode bits). */
import { chmodSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { join } from 'node:path';

// Name the Windows tools by path: Git for Windows puts a different whoami first on PATH.
const system32 = name => join(process.env.SystemRoot || 'C:\\Windows', 'System32', name);

let userSid = null;
/** The current user's SID, read once with whoami (language independent). */
export function currentUserSid() {
  if (userSid) return userSid;
  const out = execFileSync(system32('whoami.exe'), ['/user', '/fo', 'csv', '/nh'], { encoding: 'utf8', timeout: 10000, windowsHide: true });
  const match = /S-1-\d+(?:-\d+)+/.exec(out);
  if (!match) throw new Error('Could not read the current Windows user.');
  return (userSid = match[0]);
}

let warnedAclBlock = false;
function warnWindowsAclSkipped(tool, err) {
  if (warnedAclBlock) return;
  warnedAclBlock = true;
  const detail = err?.code ?? err?.status ?? err?.message ?? 'blocked';
  console.warn(`[strata] Warning: could not tighten Windows permissions via ${tool} (${detail}); continuing with default user-profile ACL.`);
}

/** Everyone, Authenticated Users, SYSTEM, Administrators, Users. /inheritance:r keeps them where they are entries of the file itself. */
const SHARED_SIDS = ['S-1-1-0', 'S-1-5-11', 'S-1-5-18', 'S-1-5-32-544', 'S-1-5-32-545'];
/** The icacls arguments that take the inherited and the shared entries away and leave `sid` full control. `inherit`: the flags for the files in a folder. An account that somebody named on the file itself keeps its entry. */
const onlyFor = (path, sid, inherit = '') => [path, '/grant:r', `*${sid}:${inherit}F`, '/inheritance:r', '/remove', ...SHARED_SIDS.filter(s => s !== sid).map(s => `*${s}`)];

/** True when the file is limited to its owner, false when Windows did not do it: the caller decides whether the file may stay. */
export function makePrivate(path, { platform = process.platform, exec = execFileSync } = {}) {
  if (platform !== 'win32') { chmodSync(path, 0o600); return true; }
  // #12518: third-party Windows HIPS (e.g. Huorong) may silently block icacls.exe / whoami.exe (status -1 / 4294967295).
  // Degrade gracefully to the default per-user profile ACL instead of aborting startup.
  let sid;
  try { sid = currentUserSid(); }
  catch (err) { warnWindowsAclSkipped('whoami.exe', err); return false; }
  try {
    // Grant first, then drop every inherited entry, so the file is never left without an owner entry.
    exec(system32('icacls.exe'), onlyFor(path, sid),
      { stdio: 'ignore', timeout: 15000, windowsHide: true });
  } catch (err) {
    warnWindowsAclSkipped('icacls.exe', err);
    return false;
  }
  // The owner too, so a file an elevated run made is not left owned by Administrators (needs the right to; best effort).
  try { exec(system32('icacls.exe'), [path, '/setowner', `*${sid}`], { stdio: 'ignore', timeout: 15000, windowsHide: true }); } catch { /* the explicit entry above already opens it to the user */ }
  return true;
}

/**
 * Owner-only folder. POSIX: mode 0700. Windows: a protected ACL naming only the current user that the files made inside inherit,
 * so a file written later (a chat saved every second) is private without a tool run per write.
 */
export function makePrivateDir(path, { platform = process.platform, exec = execFileSync } = {}) {
  if (platform !== 'win32') { chmodSync(path, 0o700); return; }
  // #12518: graceful fallback when Windows HIPS blocks icacls.exe so opening the chat library never fails.
  let sid;
  try { sid = currentUserSid(); }
  catch (err) { warnWindowsAclSkipped('whoami.exe', err); return; }
  try {
    exec(system32('icacls.exe'), onlyFor(path, sid, '(OI)(CI)'),
      { stdio: 'ignore', timeout: 15000, windowsHide: true });
  } catch (err) {
    warnWindowsAclSkipped('icacls.exe', err);
  }
}
