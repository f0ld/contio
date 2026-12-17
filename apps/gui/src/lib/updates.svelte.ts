// App update state, shared by the Settings page and the "update available"
// hint in the header. Checks at startup and every 6 hours (desktop app only).

import { errorText } from "$lib/daemon";
import {
  isDesktop,
  updateCheck,
  updateInstall,
  updateSetChannel,
  updateStatus,
  type AvailableUpdate,
  type UpdateChannel,
  type UpdateStatus,
} from "$lib/desktop";

const CHECK_EVERY_MS = 6 * 60 * 60 * 1000;

class Updates {
  status = $state<UpdateStatus | null>(null);
  available = $state<AvailableUpdate | null>(null);
  checking = $state(false);
  installing = $state(false);
  checkedAt = $state<Date | null>(null);
  error = $state<string | null>(null);

  async load() {
    try {
      this.status = await updateStatus();
    } catch (e) {
      this.error = errorText(e);
    }
  }

  async check() {
    if (!isDesktop() || this.checking) return;
    this.checking = true;
    this.error = null;
    try {
      if (!this.status) await this.load();
      this.available = await updateCheck();
      this.checkedAt = new Date();
    } catch (e) {
      this.error = errorText(e);
    } finally {
      this.checking = false;
    }
  }

  async setChannel(channel: UpdateChannel) {
    try {
      this.status = await updateSetChannel(channel);
      this.available = null;
      await this.check();
    } catch (e) {
      this.error = errorText(e);
    }
  }

  /** Restarts the app on success, so this only returns on failure. */
  async install() {
    this.installing = true;
    this.error = null;
    try {
      await updateInstall();
    } catch (e) {
      this.error = errorText(e);
    } finally {
      this.installing = false;
    }
  }
}

export const updates = new Updates();

export function startUpdateChecks(): () => void {
  if (!isDesktop()) return () => {};
  updates.load().then(() => updates.check());
  const timer = setInterval(() => updates.check(), CHECK_EVERY_MS);
  return () => clearInterval(timer);
}
