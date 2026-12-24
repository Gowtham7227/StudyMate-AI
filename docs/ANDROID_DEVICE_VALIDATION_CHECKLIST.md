# StudyMate AI — Android Physical Device Validation Checklist

> **Honesty Boundary:** Automated Vitest (`jsdom`) tests validate React state, ARIA labels, and CSS breakpoints only. **Physical Android device testing has NOT been marked complete until a human QA tester runs every check below on real Android hardware.**

---

## Target Devices & Browsers
- Entry-level Android (360dp width, Android 11+, Chrome Mobile)
- Mid-range Android (393dp–412dp width, Android 13/14, Chrome Mobile + installed PWA mode)
- Network profiles: 4G, throttled 3G, brief Wi-Fi/cellular handoff drop, offline toggle

---

## 14-Point Verification Checklist

| # | Area | Verification Steps | Pass Criteria | Tested On Device? |
|---|---|---|---|---|
| 1 | **Login & Onboarding** | Open `/`, register or log in with recovery code, accept parent acknowledgement | Zero clipped buttons; recovery code copyable; JWT + CSRF stored safely without page reload loop | Pending |
| 2 | **Curriculum Selection** | Open Curriculum Navigator -> switch Board/Class (`AP SSC`, `CBSE`, `ICSE`, `ISC`, `BIEAP MPC/BiPC`) and Medium | Selectors usable with one thumb; >= 44px touch targets; confirmation modal readable cleanly on 360px screen | Pending |
| 3 | **Voice Permissions** | Tap Mic button for the first time | Android Chrome prompts for `RECORD_AUDIO`; granting proceeds cleanly; denying shows clear recovery instruction without crash | Pending |
| 4 | **Microphone Recording** | Hold/tap record and speak EN, TE, and Tanglish | Live audio indicator active; cleanly captures PCM/audio without cutting off first word; stops deterministically | Pending |
| 5 | **Speech Interruption (Barge-In)** | Tap stop or speak while TTS audio is playing | TTS playback stops immediately (`client_barge_in`), old audio chunks ignored, new turn starts cleanly | Pending |
| 6 | **Live STT & TTS Playback** | Speak `"Quadratic equations explain cheyandi"` | Accurate transcript shown; Gnani Timbre Telugu/English audio plays over phone speaker & Bluetooth headset | Pending |
| 7 | **Camera Permission** | Tap textbook/camera attachment icon | Prompt opens native Android camera or gallery picker safely; denial shows polite fallback message | Pending |
| 8 | **Photo Capture & Upload** | Snap 3MB textbook page and upload | Image validated client-side (<= 4MB), thumbnail previews cleanly without overflowing viewport width | Pending |
| 9 | **Handwriting Recognition** | Upload (a) clear math steps and (b) intentionally blurry/dark photo | Blurry image triggers safe retry prompt (`ocr_uncertain=true`) without deducting mastery or logging misconception | Pending |
| 10 | **Network Interruption** | Toggle Airplane Mode mid-turn or during audio send, then reconnect | Error alert shown clearly; student's typed draft / pending quiz intact; retrying succeeds seamlessly | Pending |
| 11 | **Background & Foreground Transitions** | Minimize Chrome / switch apps mid-session for 60s, return to tab | Session/JWT refreshes cleanly if needed; WebSocket reconnects or HTTP turn resumes without losing progress | Pending |
| 12 | **Small-Screen Layouts (360dp)** | Inspect Composer, Math KaTeX formulas, Dashboard charts, Mock Exam timer | Zero horizontal body overflow; KaTeX blocks scroll smoothly within containers (`-webkit-overflow-scrolling: touch`) | Pending |
| 13 | **Telugu Keyboard Input** | Type Telugu Unicode (`వర్గ సమీకరణాలు solving`) via Gboard Telugu | Gboard IME composition commits smoothly; Mixed Telugu+Tanglish search & submission preserve Unicode accurately | Pending |
| 14 | **Long Learning Sessions** | Complete a 15-turn multi-agent session (Teach -> Quiz -> Evaluate -> Remediate -> Mock) | No visible memory leak, scroll lag, or stalled audio queue; `"Let's continue."` restores state cleanly on reopen | Pending |

---

## Physical Hardware Execution Log (Phase U — Human QA Sign-Off)

> Fill one row per physical device tested. Do **not** log jsdom or headless Chromium runs here.

| Run Date (UTC) | Device Model | Android OS Version | Browser & Version / PWA? | Network Profile Tested | Checklist #1–#14 Summary | Long-Session Turns Completed | Tester Name / Role | Hardware Result (`PASS` / `FAIL` / `PENDING`) |
|---|---|---|---|---|---|---|---|---|
| _Pending_ | _e.g., Redmi Note 12 / Pixel 6a_ | _e.g., Android 13 / 14_ | _e.g., Chrome Mobile 131_ | _4G / Throttled 3G / Airplane toggle_ | _14/14 Pending_ | _0 / 15_ | _Unassigned_ | **Pending Hardware Execution** |
