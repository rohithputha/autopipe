# AutoPipe interaction design: humans and long-running agents

Status: exploration (December 2026). Scope: UI, UX and workflows for the move from scripted agents to long-running
Claude agents (one Researcher, one Engineer per candidate). Nothing here changes code; the last section lists what the
backend must expose for any of it to work.

Mockups: open [`mockups/index.html`](mockups/index.html) in a browser (no build, no network). Screenshots of every
screen are in [`screenshots/`](screenshots/).

---

## 1. The problem

Today's UI is a run page that polls a state machine: a timeline of events, a leaderboard, a Gate 1 form and a Gate 2
button. That works when "agents" are scripted and a run finishes in minutes. It breaks when:

- **Work runs for hours, in parallel.** Five Engineer sessions, each running for 2-8 hours, each producing dozens of
  tool calls, pip installs, training logs and 5-15 scored submissions. Nobody will read 4,000 events. The UI has to
  answer *"what changed since I last looked, and does any of it need me?"*, not *"what happened"*.
- **Autonomy is real, so it is opaque.** A scripted agent's behaviour was in the code; a Claude agent's choices are
  in its head. Humans need the *why* (hypothesis, evidence, cost) close to every result, or they will either micromanage
  or rubber-stamp.
- **The direction of traffic reverses.** Before, humans only acted at the two gates. Now agents ask questions, hit
  budget ceilings and pause, and humans send direction into sessions that are already running. Each exchange has a
  sender, a receiver, a deadline and a cost of delay. If these exchanges aren't modelled explicitly they turn into an
  interrupt storm.
- **There are several humans with different jobs.** The person who knows what "within 2 m" means on a loading dock
  (a safety manager) is not the person who should approve $40 of extra spend (an ML lead), and neither is the ops
  engineer who will deploy and get the complaints.
- **The core promise is evidential.** *"No pipeline ships without beating a baseline on an eval set the user signed
  off."* Gate 1 and Gate 2 are where that promise is kept or broken. A gate that people click through without looking
  is worse than no gate, because it launders a weak result.

Design goal in one line: **let people spend their attention only where their judgement changes the outcome, and make
every such moment self-contained, evidenced and reversible.**

### Personas used in the mockups

| Persona | Role | Attention budget | What they must be able to do |
|---|---|---|---|
| **Dana Ortiz**, EHS (safety) manager | Domain expert. Owns "what counts as an incident". Labels eval items, answers domain questions. | 2-3 short sessions a day, often on a phone on the warehouse floor | Answer "does this count?" fast, with the clip in front of her. Never see a loss curve. |
| **Priya Raman**, ML lead | Owns the run: plan, spend, approval. | Checks in a few times a day; one deep session to approve | See the plan before compute is spent; approve budget with context; judge the winner without being fooled. |
| **Marcus Lee**, ops engineer | Deploys the export; receives flags from production | Episodic | Get the image + API; route wrong outputs back as eval items. |

### Worked example used throughout

`forklift_proximity` at a fictional "Dock B" site: 148 CCTV clips (21.4 h) from 4 cameras; alert when a forklift is
within 2 m of a person; metric event F1@IoU0.5, min acceptable 0.75; budget $120 API, 20 GPU-h, 24 h wall clock,
$20 per agent session by default. Candidates:

| id | approach | family |
|---|---|---|
| C0 | VLM zero-shot, 1 fps, per-frame yes/no, merge positives | baseline |
| C1 | YOLO11-m + ByteTrack + floor homography + 2 m rule | composition |
| C2 | RT-DETR-s fine-tuned on 4,200 frames auto-labelled by a teacher (Grounding DINO-L + SAM 2), + homography | fine-tune / distill |
| C3 | Motion gate, then VLM verification on candidate windows | composition |
| C4 | Pose (feet keypoints) + forklift footprint segmentation for the distance | composition |

The story the mockups tell: Gate 1 v1 had 71% agreement because the auto-labeller counted the seated forklift operator
as a "person within 2 m". The spec was revised ("operator on the vehicle is not a pedestrian; distance is measured on
the floor between the vehicle footprint including forks and the pedestrian's feet"), eval_v2 reached 87%. Later, the
C1 Engineer asks for a missing calibration on the yard camera, the C2 Engineer hits its $35 ceiling mid-distillation,
Priya steers C4 away from a too-large pose model, and C2 wins Gate 2 at test F1 0.86 vs the baseline's 0.55.

---

## 2. Touchpoint map

Every place direction, input or output crosses between humans and the system. **H→S** = human to system,
**S→H** = system to human. "Blocking" says what stops while the exchange is open.

| # | When | Direction | Who (human) | What | Blocking | Sync / async |
|---|---|---|---|---|---|---|
| T1 | Intake | H→S | Requester | Vague request in free text ("flag forklifts getting too close to people") | — | live |
| T2 | Intake | S→H | Requester / domain expert | Clarifying questions (≤3, each with a proposed default and *why it matters for the metric*) | spec draft | live, falls back to async |
| T3 | Intake | H→S | Requester | Data upload; optional existing labels; camera calibration files | profiling | live |
| T4 | Intake | S→H | Requester, ML lead | Data profile: cameras, durations, fps, night share, corrupt files, missing calibration, what it implies | — | async OK |
| T5 | Spec | H↔S | Requester, ML lead | Task Spec draft: edit metric, threshold, latency/cost limits, budget | eval build | live |
| T6 | Gate 1 | S→H | Domain expert(s) | 20-50 auto-labelled eval items to accept / fix / reject | **whole run** | async, mobile-friendly |
| T7 | Gate 1 | S→H | Requester, domain expert | Low agreement: "you and the labeller disagree about X; here is the proposed spec change" | whole run | async |
| T8 | Plan | S→H | ML lead | Research plan: 3-6 candidates with sources, rationale, expected cost/quality; budget split | compute | async with timeout |
| T9 | Plan | H→S | ML lead | Edit plan: drop/add a candidate, change a budget split, add a constraint ("must run on T4") | compute | async |
| T10 | Running | S→H | Everyone (filtered) | Progress: per-candidate best dev F1, submissions with hypotheses, failure cases, spend | — | ambient |
| T11 | Running | H→S | ML lead, domain expert | Steering message into one session or broadcast to all ("ignore night clips from cam2 before 06:00") | — (queued) | async |
| T12 | Running | S→H | Sender | Steering receipt: delivered, read, *interpreted as …*, acted on in submission #n | — | async |
| T13 | Running | H→S | ML lead | Interrupt / pause / resume / kill / pin a candidate; fork a candidate with a new hypothesis | that session | live |
| T14 | Running | S→H | Routed by question type | Agent question (`ask_human`) with options, recommended default, deadline, what happens meanwhile | that session (or not) | async |
| T15 | Running | S→H | Budget owner | Budget ceiling reached: session paused; request to raise with spend breakdown and expected gain | that session | async |
| T16 | Running | S→H | ML lead | Anomaly / integrity alerts: suspected leakage, dev-test gap, simulated model used, sandbox failures | maybe run | push |
| T17 | Gate 2 | S→H | ML lead (+ domain expert co-sign) | Winner vs baseline on frozen test split, per-slice metrics, failure cases, cost, latency, provenance | export | async, deep session |
| T18 | Gate 2 | H→S | ML lead | Approve / reject / "run one more round on X" | export | async |
| T19 | Export | S→H | Ops | Docker image, `POST /process`, CLI, report, manifest | — | async |
| T20 | Post-deploy | H→S | Ops, domain expert | Flag a wrong output (false alarm / miss) from production | — | async, mobile |
| T21 | Post-deploy | S→H | Domain expert, ML lead | Flags clustered into candidate eval items; confirm → eval_v3; re-score finalists; optional new run | re-run | async |

Three things fall out of the map:

1. **Most traffic is async and S→H.** Only intake (T1-T5) and steering moments are naturally live. The product's
   centre of gravity should be *async review*, not a live console.
2. **Blocking scope differs per exchange** and must be visible: Gate 1 blocks the run; a budget pause blocks one
   session; most agent questions should block nothing (the agent proceeds on the stated default).
3. **Routing by role matters more than routing by run.** Dana should get T2, T6, T7, some T14 and T20; Priya gets T8,
   T9, T15, T16, T17. Sending everything to everyone is the main source of interruption fatigue.

---

## 3. Three interaction models

The three models below are deliberately different in *where the human's attention is anchored*: on live state
(A), on a narrative record (B), or on pending decisions (C).

### Model A: Mission Control (spatial, live, state-anchored)

**Idea.** One screen shows the whole run as a set of parallel lanes, one per agent: status, current activity, best
dev F1 over time, spend vs ceiling, the last submission. Click a lane to open a drawer with the agent's live
transcript and a steering composer. Plan review is a "flight plan" grid before launch; Gate 2 is a side-by-side
compare. Alerts appear as banners on the board.

Mockup: [`mockups/mission-control.html`](mockups/mission-control.html).

**Strengths**
- Best at *simultaneity*: you see that C2 is training, C1 is blocked on a question and C4 is idle, at a glance.
- Steering is close to the thing being steered; interventions (pause, pin, kill, message) are one click from the lane.
- Good for the first hours of a run, demos, and debugging the platform itself.
- Budget burn is visible continuously, so overspend never surprises.

**Weaknesses**
- **Rewards watching.** It assumes someone is in front of it; async users return to a board that shows *now*, not
  *what changed*, and has no memory of what they already saw.
- Encourages micromanagement: live loss curves invite steering that the agent would have handled.
- Does not scale past ~8 lanes; summaries collapse into sparklines without the *why*.
- Weak for domain experts (Dana does not care about lanes) and poor on mobile.
- Decisions are scattered across lanes; it is easy to miss that one session has been paused for three hours.

**Fits:** ML engineers and the platform team during active development; short, intense runs; a wall display.

### Model B: Lab Notebook (narrative, chronological, record-anchored)

**Idea.** The run is a single document written by the agents and the humans together, newest at the bottom like a
lab notebook. Each entry is typed: *intake*, *data profile*, *plan*, *hypothesis → submission → result*, *question*,
*decision*, *human note*. Each entry shows its evidence inline (failure clips, diffs, metric deltas). Humans steer by
writing margin notes on an entry ("this is wrong, cam2 lights were off") which are delivered to the relevant agent and
answered in-thread. A Researcher-written digest sits at the top of each day.

Mockup: [`mockups/lab-notebook.html`](mockups/lab-notebook.html).

**Strengths**
- **Explains itself.** Every result sits next to its hypothesis and evidence; the reasoning chain is auditable, which
  is what trust needs and what the Run Report becomes almost for free.
- Steering is contextual: a note anchored to a specific failure case is far less ambiguous than a chat message.
- Natural for async: "unread since Tuesday 14:10" is a scroll position.
- Plan review and spec edits feel like editing a document, which is how ML leads already review proposals.

**Weaknesses**
- Long. Five agents × 10 submissions × rich entries is a lot of scrolling; without strong digests it drowns people.
- Parallelism is flattened into a sequence; "what is C3 doing right now?" requires filtering.
- Pending decisions are entries among entries; a budget pause can scroll out of view.
- Labeling 48 items does not fit the notebook form; it has to break out into a tool anyway.

**Fits:** ML leads and researchers who want to understand *why*; audits and post-mortems; long runs reviewed once or
twice a day; regulated settings where the record matters.

### Model C: Decision Inbox (queue, role-routed, decision-anchored)

**Idea.** The run is invisible unless it needs you. Everything S→H that needs a human is a **decision card** in a
role-routed inbox: Gate 1 batches, agent questions, budget requests, plan approval, Gate 2. Each card is
self-contained: the question, options, the agent's recommendation, the default and deadline, what is blocked, and
the evidence needed to decide, nothing else. Push notifications deep-link to a card; most cards are answerable on a
phone in under a minute. Progress is a once-or-twice-daily digest card, not a live view.

Mockup: [`mockups/decision-inbox.html`](mockups/decision-inbox.html).

**Strengths**
- **Minimum interruption cost.** Attention is spent only on decisions; everything has a default, so silence is safe.
- Role routing is native: Dana sees only "does this count?" cards; Priya sees spend and approvals.
- Excellent on mobile and across time zones; the agents keep working while humans sleep.
- Makes blocking scope and cost of delay explicit ("C2 has been paused 3 h 10 min; $0 spent while paused").

**Weaknesses**
- **Context starvation.** A card that says "raise to $40?" without the story invites rubber-stamping (approve to make
  the badge go away) or reflexive denial.
- Agency is reactive: the human never gets a moment to say "you're all going the wrong way" unless the system asks.
  Steering has nowhere natural to live.
- Hides the run's shape; trust in the final result is lower because nobody watched it form.
- Quality depends entirely on agents asking the right questions at the right time.

**Fits:** domain experts, budget approvers, executives; mature, repeat use where the process is trusted; mobile.

### Side by side

| | A. Mission Control | B. Lab Notebook | C. Decision Inbox |
|---|---|---|---|
| Anchor | live state | narrative record | pending decisions |
| Best question answered | "what is happening?" | "why did this happen?" | "what do you need from me?" |
| Async return | poor (no memory) | good (unread marker) | excellent |
| Steering | strong, live | strong, contextual | weak |
| Interruption load | high (self-inflicted) | medium | lowest |
| Trust / evidence | medium | highest | low unless cards are rich |
| Mobile | poor | medium | excellent |
| Scales to many agents | ~8 lanes | needs digests | yes |
| Rubber-stamp risk at gates | medium | low | **high** |
| Main user | ML engineer | ML lead / researcher | domain expert / approver |

---

## 4. Recommendation: "Brief + Decisions + Threads" (a hybrid)

Mockup: [`mockups/recommended.html`](mockups/recommended.html) (10 screens).

Build the product around the **Decision Inbox's contract** (nothing reaches a human unless it needs them, everything
has a default and a deadline), give it the **Lab Notebook's evidence** (every card, result and gate carries its
hypothesis, failure cases and provenance), and keep **Mission Control as a secondary, optional view** for people who
want to watch.

Concretely, a run has four surfaces:

1. **Brief** (home of a run). A server-generated "since you last looked" summary: what changed, why, what's
   blocked, spend. Then a compact candidate table (one row per Engineer: state, best dev F1, trend, spend, last
   hypothesis). This replaces the event timeline as the default view. The Researcher agent writes the prose;
   the numbers come from the event store, not from the model.
2. **Decisions.** The role-routed queue. Cards for Gate 1, Gate 2, plan approval, agent questions, budget requests,
   integrity alerts. Each card: question, options, recommendation, default + deadline, blocked scope, evidence. Shared
   across runs at the workspace level (the inbox), and filtered per run.
3. **Threads.** One per agent session, notebook-style: typed entries (hypothesis → submission → result, notes,
   questions), with a steering composer at the bottom that shows delivery and *interpretation* receipts. This is where
   steering lives, anchored to evidence.
4. **Live board** (optional). The Mission Control lanes for people who want them, reached from the Brief.

Plus two focused tools that do not fit any feed: the **labeling tool** (Gate 1 and post-deploy flags) and the
**Gate 2 review** (structured, with a blind spot-check).

### Why this and not one pure model

- The run is long and async; the inbox contract is the only thing that keeps interruptions bounded as the number of
  agents grows.
- But an inbox alone produces rubber-stamped gates and budget approvals. Every decision card therefore embeds the
  relevant notebook evidence, and the two gates are *structured reviews*, not buttons.
- Steering is the one thing the inbox cannot do. Threads give it a home that is anchored to evidence (reply to a
  failure case) rather than a free-floating chat.
- Mission Control is cheap to offer once the event stream exists, and some users (and demos) want it, but it should
  not be the default because it rewards watching over deciding.

### Design rules (opinionated)

1. **Every ask has a default and a deadline.** `ask_human` without a default is a lint error in the agent harness. If
   no human answers in time, the agent proceeds on the default and the card says "decided by default". Humans can
   reopen it.
2. **Non-blocking by default.** Only gates, budget ceilings and integrity alerts block. An agent question pauses
   nothing unless the agent explicitly declares that it cannot proceed, and says why.
3. **Route by role, not by run.** Question types map to roles (domain → Dana, spend → Priya). Agents tag questions
   with a type; the platform routes. Max 1 push per person per hour per run unless it blocks the run.
4. **Batch the small stuff.** Non-urgent questions are held and delivered as one card ("3 questions from the
   Engineers") at most twice a day.
5. **Steering is a message with a receipt, not a command.** The agent must acknowledge with its interpretation
   ("I'll exclude cam2 clips with timestamps before 06:00 from training data; eval is frozen, so they stay in eval")
   and link the submission that acted on it. Unacknowledged messages are visible.
6. **The eval set is out of reach of steering.** Any message that implies changing the eval (detected by the agent,
   enforced by the platform: agents have no write path to eval) becomes a proposed *eval revision* card that
   invalidates comparisons and needs Gate-1-style confirmation.
7. **Numbers come from the platform, prose from agents.** Every metric, cost and count shown in summaries is
   rendered from the event store; agent-written summaries can reference them but never restate them in free text.
   This makes summaries trustworthy and keeps hallucinated numbers out of the UI.
8. **Provenance is always one glance away.** Every model in a candidate shows a badge: *real weights* (with source
   and licence), *API model*, or *simulated stand-in*. A pipeline containing a simulated block cannot reach Gate 2
   without a red banner and an explicit acknowledgment.
9. **Gates resist rubber-stamping.** Gate 1 plants 4 "known" items (from the user's own labels) and reports reviewer
   attention; it puts items where the teacher models disagree first. Gate 2 requires a blind spot-check (watch 5 clips
   where winner and baseline disagree, say which is right, then reveal) and shows per-slice results before the
   approve button is enabled.
10. **Pausing is cheap and visible; killing is deliberate.** Budget ceilings pause, never kill. Kill requires a reason
    that goes in the report.

### Key workflows

#### W1. Intake: vague request → Task Spec (T1-T5)
1. Requester types: "Flag when forklifts get too close to people on our CCTV." and drops a folder of clips.
2. Upload starts immediately; the Data Profiler runs on the first clips while the conversation continues.
3. The Spec agent replies with a draft spec on the right (live, editable) and asks at most 3 questions, each with a
   proposed default and the reason it matters: *"How close is too close? I'll use 2.0 m measured on the floor.
   (Changes which events count; the metric depends on it.)"* / *"Does the operator riding the forklift count as a
   person?"* / *"Is a 30 s delay acceptable? (Lets us use a bigger model.)"*
4. The data profile lands as a message: 148 clips, 4 cameras, 31% night (IR), 6 unreadable, **cam3 has no
   calibration** ("distance in metres needs either calibration or floor markings; I'll ask later if it matters").
5. Requester answers two questions, skips one (default applies, marked as such), adjusts budget, and clicks
   **Build eval set**. The spec is versioned (`spec v1`).
6. Requester assigns Gate 1 to Dana (domain expert) from a role picker; Dana gets a card, not an email thread.

#### W2. Gate 1 at scale (T6-T7)
1. Dana opens the card (phone or desktop): "48 clips to check, ~12 min. Blocks the whole run."
2. Tool shows one clip at a time, looped around the proposed event, with the auto-label drawn (boxes, distance line,
   event span). Keyboard: `A` accept, `F` fix (drag event bounds / toggle), `R` reject (unusable), `?` add note.
3. Items are ordered by teacher disagreement first, stratified across cameras and day/night. 4 planted items from the
   requester's own labels measure attention, quietly.
4. Live agreement meter. If agreement trends below 80%, the tool says why: "8 of your 11 fixes are 'operator on
   forklift'". At the end, below threshold, the Spec agent proposes a concrete spec change; the requester accepts or
   edits it; a new eval draft is built and only the *affected* items are re-reviewed.
5. At ≥80% the eval freezes as `eval_v2` (content hash shown). The test split is sealed; nobody sees test numbers
   until Gate 2.

#### W3. Plan review before compute (T8-T9)
1. Researcher finishes (≈20 min, ~$3) and posts **Plan ready** to Priya with a 48 h default-approve timeout (or
   "auto-start the baseline now, hold the rest", which is the recommended default: baselines are cheap and every
   other candidate needs one).
2. The plan shows each candidate as a card: approach, blocks, sources (paper/model card links with the claim taken
   from each), why it might win, why it might fail, expected F1 range, expected cost (API $, GPU-h), and whether
   the models are available as real weights.
3. Priya drops C3 (too similar to C0), adds a constraint to C4 ("pose model must fit T4 latency"), shifts $15
   from C3 to C2, and approves. Edits become the first message in each Engineer's thread so the agent knows
   *why* its brief changed.

#### W4. Reading progress without drowning (T10)
1. Priya opens the run after lunch. The Brief says: *since 09:40, 7 submissions, best dev F1 0.84 → 0.88 (C2, night
   recall up after adding IR frames), C1 waiting on Dana for 2 h 10 min (yard calibration), C2 paused at its $35
   ceiling, C4 dropped its pose model per your note.*
2. Below, the candidate table: C2 0.88 ↑, C1 0.81 (blocked), C4 0.84, C0 0.58 (baseline, done).
3. Each row expands into the latest hypothesis and its result in one line. Clicking opens the thread.
4. Nothing on this screen is a live log. The live board is one click away for people who want it.

#### W5. Steering a running agent (T11-T13)
1. In C4's thread, Priya replies to submission #3's latency line: "ViTPose-H won't fit the T4 budget. Try
   RTMPose-m and only run pose on frames where a forklift is within 5 m."
2. The composer shows: *queued → delivered (agent mid-training, will read at next step) → read → interpreted*: the
   agent restates the instruction and its plan; Priya can correct the interpretation.
3. The next submission (#4) carries a "responds to Priya's note" link; the Brief mentions it.
4. Other controls on the thread header: **Pin** (protect from automatic stopping), **Pause**, **Fork** (new session
   from this point with a different hypothesis), **Stop** (requires a reason; recorded in the report).
5. Broadcast: "Ignore cam2 clips before 06:00 (lights off during retrofit)" sent to *all Engineers* produces one
   receipt per session. Because this concerns data, the platform appends: *"Eval is frozen; this affects training data
   only. To change eval, propose an eval revision."*

#### W6. Agent asks, human answers asynchronously (T14)
1. C1's Engineer calls `ask_human(type=domain_data, options=[…], default="exclude cam3 from the proximity rule",
   blocks=false, deadline=4h)`.
2. Routing sends it to Dana (domain) with a push: *"Yard camera has no calibration. Is the yellow lane 3.5 m wide?"*
   The card shows the frame with the lane highlighted, the agent's three options, its recommendation, and "C1 keeps
   working on cams 0-2 meanwhile".
3. Dana answers on her phone: "Lanes are 3.0 m, I'll send the CAD drawing later". The free-text answer is delivered;
   the agent re-runs with 3.0 m and replies in-thread; the card closes with the outcome attached.
4. If nobody answers in 4 h, the default applies, the card turns grey ("decided by default") and stays reopenable.

#### W7. Budget request (T15)
1. C2's session hits its $35.00 ceiling (raised from the $20 default at plan review). It is paused (sandbox
   snapshotted, GPU released). A card goes to Priya (budget role) only: "C2 paused at $35. Raise to $55?"
2. The card shows: spend breakdown (teacher labelling $24.80, agent tokens $10.20), GPU-h used, current best dev
   F1 and trajectory, the agent's stated plan for the next $20 and expected gain ("+2 to +4 pts"), the run-level
   remaining budget, and the alternatives: raise to $55 / $45, or stop and keep the best submission. The platform
   adds context the agent did not volunteer ("the largest error bucket is racking occlusion, not night"), so the
   approver is not judging the agent's case on the agent's framing alone.
3. Priya raises to $45 with a note ("label 1,400 night frames, not 2,800"). The session resumes with the note as its
   first message. The receipt shows interpretation.

#### W8. Gate 2 (T17-T18)
1. Stop condition reached (C2 ≥ 0.75 and two rounds with <1 pt gain). The card for Priya (approve) and Dana
   (co-sign: failure cases) opens a structured review.
2. Step 1, **blind spot-check**: 5 clips where C2 and the baseline disagree; reviewer says which output is right,
   then sees the reveal. ("You agreed with C2 on 4/5.")
3. Step 2, **evidence**: test F1 with a bootstrap interval vs baseline, per-slice table (day/night, per camera),
   latency p95 on T4, cost per video hour, failure-case gallery grouped into clusters (occluded by racking, operator
   dismounting, wet-floor reflections at cam3).
4. Step 3, **provenance**: every block's model, weights source and licence, real/simulated, code hash, eval hash,
   training-data hash with the train/eval overlap check result.
5. Approve (with a short rationale that goes in the report), Reject, or "One more round on: cam3 reflections" (opens
   a budget card). Export builds the Docker image + API + report.

#### W9. Post-deploy feedback (T20-T21)
1. Every alert the deployed pipeline raises carries a "wrong?" link (also in the HTTP API response as a
   `feedback_uri`). Dana flags 9 false alarms and 5 misses in a week from her phone.
2. The platform clusters flags ("forklift parked behind racking, person walking past: 2D overlap, not 2 m"), and
   posts a card: "Add 14 items to eval as eval_v3?" with Gate-1-style confirmation of the new labels only.
3. On confirmation, the platform re-scores the shipped pipeline and the other finalists on eval_v3 (no new spend),
   shows the drop (0.86 → 0.81 on v3), and offers "start a focused run on this cluster" with a pre-filled budget.

### Open questions

1. **Who owns the default?** Should the agent choose the default for its own question, or should the platform
   enforce a conservative default per question type (e.g. "exclude" over "assume")?
2. **How much of the agent's transcript should humans ever see?** Raw tool calls are useful for debugging and harmful
   for trust (they look chaotic). Proposal: hidden behind "raw log" per entry, never in the Brief.
3. **Can domain experts steer?** Dana's notes are valuable ("night shift uses the north door"), but she cannot weigh
   cost. Proposal: domain notes are delivered as *context*, not instructions, and never change budgets.
4. **Test-split visibility.** Gate 2 reveals test metrics. If the reviewer then asks for "one more round", has the
   test split been used for selection? Proposal: one reveal per test split version; a second round re-seals and
   requires a fresh held-out slice or explicit acknowledgement in the report.
5. **Budget authority.** Fixed thresholds (≤$20 auto-approve within run budget) vs always ask. How to stop
   approvals from becoming reflexive?
6. **Multiple reviewers at Gate 1.** If two domain experts disagree with each other, is that a spec problem or a
   people problem? Report inter-annotator agreement separately from human-vs-auto-label agreement?
7. **Mobile labeling quality.** Is a 6-inch screen good enough to judge "within 2 m"? Possibly allow accept/reject on
   mobile but require desktop for "fix".
8. **Agent-written summaries.** How do we evaluate that the Brief is faithful? (Rule 7 helps; we may also want a
   "show sources" toggle per sentence.)

---

## 5. What the backend must expose

The recommended design is mostly a rendering of a few backend objects. If these exist, all three models (and the
hybrid) can be built on them; if they don't, the UI will end up re-deriving them from logs, badly.

1. **A typed, append-only run event stream with causal links and per-user cursors.** Every event has `actor`
   (agent session or human), `candidate_id`, `kind` (submission, steer, steer_ack, question, answer, budget_pause,
   budget_raise, gate, integrity_alert, …), and links (`responds_to`, `acted_on_in`, `supersedes`). The server keeps
   a `last_seen` cursor per user per run and serves `GET /runs/{id}/brief?since=cursor`: counts, metric deltas,
   open decisions, and an agent-written summary that may only *reference* event ids and numbers, not restate them.
   Live views subscribe to the same stream (SSE/WebSocket).
2. **A first-class Decision object for every human ask.** Fields: `kind` (gate1, gate2, plan_approval,
   agent_question, budget_request, eval_revision, integrity), `question`, `options[]`, `recommended`,
   `default_option`, `deadline`, `blocks` (run | session | nothing), `route_to_role`, `evidence_refs[]` (clips,
   submissions, failure clusters), `resolution` (`by`: human id or `default`, `at`, `note`), `reopenable`. The
   agent's `ask_human` tool creates one and must supply a default and a blocking scope; the orchestrator applies
   the default at the deadline and tells the agent. Notifications, batching and the inbox are all queries on this
   table.
3. **Steering messages with delivery and interpretation receipts.** `POST /sessions/{id}/messages` (or broadcast to
   a run) with `delivery: next_step | interrupt`; states `queued → delivered → read → interpreted → acted_on`. The
   agent harness forces an `acknowledge(message_id, interpretation)` tool call before the next tool call after
   reading a message, and `submit_candidate` accepts `responds_to: [message_id]`. Messages are classified; anything
   touching eval data is converted into an `eval_revision` Decision because agents have no write path to eval.
   Session controls: pause, resume, interrupt, pin, fork(from_submission, hypothesis), stop(reason).
4. **A per-session budget ledger with pause-not-kill semantics.** Ledger lines by category (agent tokens, teacher
   or API model calls, GPU seconds, wall clock), live burn rate and forecast, a `paused_budget` session state that
   snapshots the sandbox and releases the GPU, `POST /sessions/{id}/budget` (new ceiling, approver, note → delivered
   to the agent on resume), and role-based authority (who may raise by how much, run-level reserve). Every raise is
   an audited Decision.
5. **Evidence and provenance attached to every submission, and a sealed test split.** A submission record carries
   the hypothesis, code hash and diff, dev metrics *per slice* (camera, day/night, any data-profile stratum),
   failure cases as clip + time range + predicted vs reference, and a model manifest with `provenance`
   (`real_weights` with source and licence, `api_model`, `simulated`) for every block, plus the train/eval overlap
   check result. Test metrics are computed but not readable by agents or the UI until Gate 2 opens; the API records
   each reveal. Gate 2 also needs `GET /runs/{id}/disagreements?a=&b=` to build the blind spot-check, and the
   deployed API needs a `feedback_uri` per output that creates flag records feeding eval revisions.
