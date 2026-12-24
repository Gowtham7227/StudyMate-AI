# StudyMate AI — Android Physical Device Validation Checklist

> **Honesty Boundary:** Automated Vitest (`jsdom`) tests validate React state, ARIA labels, and CSS breakpoints only. **Physical Android device testing has NOT been marked complete until a human QA tester runs every check below on real Android hardware.**

---

## Target Devices & Browsers
- Entry-level Android (360dp width, Android 11+, Chrome Mobile)
- Mid-range Android (393dp–412dp width, Android 13/14, Chrome Mobile + installed PWA mode)
- Network profiles: 4G, throttled 3G, brief Wi-Fi/cellular handoff drop, offline toggle

---

## 14-Point Verification Checklist (`AND-01` – `AND-14`)

> **PWA Support Added (Phase V):** [manifest.webmanifest](../frontend/public/manifest.webmanifest) and `<meta name="mobile-web-app-capable" content="yes">` in [index.html](../frontend/index.html) enable Android Chrome **"Install App / Add to Home Screen"** standalone testing alongside standard browser tabs.

| Test Case ID | Area | Execution Instructions | Expected Result | Actual Result | Defect Severity (`None` / `S0`–`S3`) | Evidence Screenshot / Log Ref | Tester Sign-off | Tested On Hardware? |
|---|---|---|---|---|---|---|---|---|
| `AND-01` | **Login & Onboarding** | Open `/`, register or log in with recovery code, accept parent acknowledgement | Zero clipped buttons; recovery code copyable; JWT + CSRF stored safely without page reload loop | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-02` | **Curriculum Selection** | Open Curriculum Navigator -> switch Board/Class (`AP SSC`, `CBSE`, `ICSE`, `ISC`, `BIEAP MPC/BiPC`) and Medium | Selectors usable with one thumb; >= 44px touch targets; confirmation modal readable cleanly on 360px screen | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-03` | **Voice Permissions** | Tap Mic button for the first time; test grant & deny paths | Android Chrome prompts for `RECORD_AUDIO`; granting proceeds cleanly; denying shows clear recovery instruction without crash | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-04` | **Microphone Recording** | Hold/tap record and speak EN, TE, and Tanglish | Live audio indicator active; cleanly captures PCM/audio without cutting off first word; stops deterministically | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-05` | **Speech Interruption (Barge-In)** | Tap stop or speak while TTS audio is playing | TTS playback stops immediately (`client_barge_in`), old audio chunks ignored, new turn starts cleanly | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-06` | **Live STT & TTS Playback** | Speak `"Quadratic equations explain cheyandi"` | Accurate transcript shown; Gnani Timbre Telugu/English audio plays over phone speaker & Bluetooth headset | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-07` | **Camera Permission** | Tap textbook/camera attachment icon | Prompt opens native Android camera or gallery picker safely; denial shows polite fallback message | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-08` | **Photo Capture & Upload** | Snap 3MB textbook page and upload; verify >4MB photo rejection | Image validated client-side (<= 4MB), thumbnail previews cleanly without overflowing viewport width; >4MB rejected cleanly | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-09` | **Handwriting Recognition** | Upload (a) clear math steps and (b) intentionally blurry/dark photo | Blurry image triggers safe retry prompt (`ocr_uncertain=true`) without deducting mastery or logging misconception | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-10` | **Network Interruption** | Toggle Airplane Mode mid-turn or during audio send, then reconnect | Error alert shown clearly; student's typed draft / pending quiz intact; retrying succeeds seamlessly | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-11` | **Background & Foreground Transitions** | Minimize Chrome / switch apps mid-session for 60s, return to tab | Session/JWT refreshes cleanly if needed; WebSocket reconnects or HTTP turn resumes without losing progress | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-12` | **Small-Screen Layouts (360dp)** | Inspect Composer, Math KaTeX formulas, Dashboard charts, Mock Exam timer; test PWA standalone launch | Zero horizontal body overflow; KaTeX blocks scroll smoothly within containers (`-webkit-overflow-scrolling: touch`) | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-13` | **Telugu Keyboard Input** | Type Telugu Unicode (`వర్గ సమీకరణాలు solving`) via Gboard Telugu | Gboard IME composition commits smoothly; Mixed Telugu+Tanglish search & submission preserve Unicode accurately | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |
| `AND-14` | **Long Learning Sessions** | Complete a 15-turn multi-agent session (Teach -> Quiz -> Evaluate -> Remediate -> Mock) | No visible memory leak, scroll lag, or stalled audio queue; `"Let's continue."` restores state cleanly on reopen | _Pending_ | _Pending_ | _Pending_ | _Unassigned_ | Pending |

---

## Physical Hardware Execution Log (Phase U — Human QA Sign-Off)

> Fill one row per physical device tested. Do **not** log jsdom or headless Chromium runs here.

| Run Date (UTC) | Device Model | Android OS Version | Browser & Version / PWA? | Network Profile Tested | Checklist #1–#14 Summary | Long-Session Turns Completed | Tester Name / Role | Hardware Result (`PASS` / `FAIL` / `PENDING`) |
|---|---|---|---|---|---|---|---|---|
| _Pending_ | _e.g., Redmi Note 12 / Pixel 6a_ | _e.g., Android 13 / 14_ | _e.g., Chrome Mobile 131_ | _4G / Throttled 3G / Airplane toggle_ | _14/14 Pending_ | _0 / 15_ | _Unassigned_ | **Pending Hardware Execution** |
