/**
 * Launch gate for public `bgrep`-first release on `blood-lang.org`:
 *   - Default (`false` in local dev): full 25-route Blood site is live.
 *   - `VITE_LAUNCH_MODE=bgrep`: `/bgrep` + `/install-bgrep.sh` stay 100% real and unredacted
 *     (with private `anomalyco/blood` / `source` links hidden), while every other route renders
 *     the hand-redacted generative-cipher Blood dossier pointing straight to `/bgrep`.
 */
export const BGREP_LAUNCH =
  (import.meta as unknown as { env?: Record<string, string | undefined> }).env?.VITE_LAUNCH_MODE === "bgrep"