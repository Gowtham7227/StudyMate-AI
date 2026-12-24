# StudyMate AI — Supervised Student Pilot Operating Protocol

> **Strict Safeguard Boundary:** Pre-pilot engineering tests use synthetic data and disposable databases exclusively. Real student participation requires **voluntary opt-in**, **verified parent/guardian acknowledgement (`parent_acknowledged=1`) for minors**, **present adult/educator supervision**, and **prior clearance of all P0 blockers**.

---

## 1. Mandatory Participation Safeguards

1. **Voluntary Opt-In:** Students or parents may decline or withdraw at any moment; students may delete their account and purge stored audio/history immediately via `DELETE /api/v1/auth/delete-account`.
2. **Parent/Guardian Acknowledgement:** Accounts for minor students MUST record `parent_acknowledged=1` during onboarding (`POST /api/v1/auth/register`) and display the plain-language Data & Privacy Notice before session start.
3. **Adult / Educator Supervision:** All pilot sessions are observed by a supervising teacher or adult moderator to step in on conceptual confusion, TTS/STT errors, or frustration.
4. **Minimum Necessary Data Collection:** Only pseudonymized nickname, board/class/stream, preferred language, and non-sensitive academic session telemetry are collected. Phone numbers, full real names, school roll numbers, and Aadhaar/government IDs must NOT be entered.
5. **No Public Exposure or Automatic Performance Sharing:** Student transcripts, answers, audio artifacts, and diagnostic mastery reports remain strictly isolated (`student_id`-scoped), expire after 24h (`AudioCleanupService.cleanup_expired_audio`), and are never shared publicly or sent automatically to third-party portals.
6. **Feedback & Incident Reporting:** Supervising educators log UI, audio, wrong-math/wrong-science, or inappropriate-response incidents using the opaque session `correlation_id` (zero raw transcripts copied into issue trackers).

---

## 2. Plain-Language Pilot Privacy Notice (Pre-Session Disclosure)

- **What StudyMate AI records:** Your practice messages, quiz scores, and selected syllabus topics solely inside your personal tutoring account so your AI teacher remembers what to revise with you.
- **Audio & photos:** Recorded speech expires automatically within 24 hours; textbook/handwriting uploads are checked cleanly without storing public links.
- **Control & deletion:** Nothing you say is shared publicly. You or your parent can erase your account and learning records immediately at any time.

---

## 3. Pilot Cohort Evaluation Worksheet

> **Non-Causal Notice:** Improvements measured on an uncontrolled pilot cohort describe observed pre/post mastery on equivalent non-identical items only and **cannot** support causal efficacy claims.

| Pseudonymous Cohort Code | Board / Pathway | Language (`en-IN` / `te-IN` / `tanglish`) | `parent_acknowledged` (`Y/N`) | Voluntary & Supervised (`Y/N`) | Baseline Diagnostic (`0.0–1.0`) | Immediate Post-Explanation / Remediation (`0.0–1.0`) | Delayed Retention `>=72h` (`PASS` / `FAIL` / `PENDING`) | Self-Confidence Calibration | Safety / Pedagogy Incidents (Opaque Ref Only) |
|---|---|---|---|---|---|---|---:|---|---|
| _Pending Real Cohort_ | _AP SSC / CBSE / ICSE / ISC / BIEAP_ | _-_ | _Required_ | _Required_ | _-_ | _-_ | _Pending_ | _-_ | _None_ |
