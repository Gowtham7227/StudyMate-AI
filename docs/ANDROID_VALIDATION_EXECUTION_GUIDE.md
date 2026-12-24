# StudyMate AI — Android Hardware Validation Execution Guide

> **Hardware-Only Policy:** Automated Vitest (`jsdom`), Playwright, Puppeteer, Selenium, headless Chrome, or desktop emulators **never** qualify as physical Android validation.

## 1. Target Environments & Cases
- **OS Range:** Android 11, Android 12, Android 13, Android 14
- **Modes:** Chrome Mobile browser tab + Android Chrome **Install App / PWA Standalone Mode** (`manifest.webmanifest`)
- **Cases Covered:** `AND-01` through `AND-14` in [ANDROID_DEVICE_VALIDATION_CHECKLIST.md](./ANDROID_DEVICE_VALIDATION_CHECKLIST.md), covering mic permissions, EN/TE/Tanglish voice barge-in, camera upload (`<=4MB` & `>4MB`), Gboard Telugu IME, airplane-mode draft recovery, 360dp accessibility, and 15-turn sessions.

## 2. Evidence Recording Contract (`POST /api/v1/validation/android-runs`)
Every executed test case MUST record:
1. Device model & explicit Android version (`Android 11`–`14`)
2. Chrome Mobile version & `pwa_mode` flag
3. Expected vs. actual observation, outcome (`pass` / `fail` / `blocked`), and defect severity (`none`, `S0`–`S3`)
4. Non-empty screenshot or ADB/network log `evidence_reference` (no student PII)
5. Human tester identity & explicit `tester_signoff` (`expires` after `30` days)

## 3. Current Execution Status
- **Status:** `Partially verified` (`jsdom` + PWA manifest verified; `0/14` physical smartphone runs executed).
