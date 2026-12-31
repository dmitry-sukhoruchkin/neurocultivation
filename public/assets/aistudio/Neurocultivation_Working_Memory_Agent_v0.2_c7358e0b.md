# Neurocultivation: Working-Memory Agent and Value-Evolution Research

**Version:** 0.2  
**Date:** 30 December 2026  
**Status:** Research and product architecture; falsifiable hypotheses, not validated claims  
**Working names:** Neurocultivation Agent / NeuroValue WM / future Neuroheterarchy

> **Core principle:** Everything in this document is a hypothesis until measurement can support, refine, or falsify it. The system must not rank people, prescribe a supposedly superior value stage, or reward a preferred ideology. Its job is to model working memory, investigate how needs and their individual/collective forms appear in behaviour and neural dynamics, and test whether neurofeedback changes measurable working-memory operations.

---

## 0. Executive summary

The first product should be an **individual Neurocultivation agent** that can model a user's working memory without requiring a FreeEEG16 device. It observes performance in short, repeated, adaptive tasks and in opt-in interactions with a generative environment. It maintains a probabilistic, revisable estimate of the user's current working-memory operations and adapts task difficulty and feedback in real time.

FreeEEG16-alpha2 is an optional additional measurement channel. It contributes 120 pairwise phase-coherence features from 16 local channels. The research question is whether these neural features improve working-memory-state estimation and real-time control beyond behavioural observations alone. The hardware must not be a prerequisite for the mass-market product.

The larger research programme is **value evolution**. Its starting ontology is a 5 × 2 matrix: five Maslow need domains, each investigated in an individual and a collective mode. This is a proposed taxonomy to test, not a validated ten-stage developmental sequence.

Neurocultivation is the individual form of self-actualization in the proposed matrix. The term *cultivation* is a culturally legible product metaphor for an intended Asian audience; it is not itself a neuroscientific construct. Neuroheterarchy is the proposed collective form of self-actualization, inspired by Jeff Hawkins's Thousand Brains Theory and spatial-temporal hierarchy. It is a later research direction, not a protocol that can be specified confidently before the individual working-memory model and group-level evidence exist.

The long-term ambition is a **working-memory-native foundation model** at the intersection of neural foundation models and generative world models. Its core should model active memory operations—not merely compress large volumes of neural time series or increase context length.

---

## 1. Epistemic rules

### 1.1 Radical doubt and measurement

The project adopts the following rules:

1. No construct is accepted because it sounds intuitively plausible.
2. No neural feature is assigned a cognitive meaning before behavioural validation.
3. No behavioural proxy is called a direct measurement of brain state.
4. No proposed need category, value category, or individual/collective distinction is assumed to exist as a separable factor before testing.
5. No hierarchy is assumed to be a mandatory order of development.
6. No neurofeedback reward is tied to a particular value, ideology, social system, or matrix cell.
7. Failed predictions and null results are retained and used to revise or reject the model.

### 1.2 Three different evidence layers

Keep these layers separate in all code, dashboards, papers, and marketing:

- **Observed data:** task responses, timestamps, choices, revisions, self-reports, neural measurements, group interactions, and documented social outcomes.
- **Model estimates:** inferred working-memory state, uncertainty, active bindings, or latent value-related dimensions.
- **Interpretations:** explanations such as "the person maintained two competing futures" or "this scenario expresses collective safety".

The UI must label estimates as estimates and display uncertainty. The system must not present an interpretation as a directly measured fact.

---

## 2. Research ontology: five needs × individual / collective

The starting matrix is:

| Need domain | Individual form (working examples) | Collective form (working examples) |
|---|---|---|
| Survival / physiological needs | Band | Tribe |
| Safety | Empire | Nation |
| Socialization / belonging | Capitalism | Socialism |
| Esteem / self-respect | Blockchain | Holacracy |
| Self-actualization | Neurocultivation | Neuroheterarchy |

These are the project's proposed correspondences. The institutional and technological examples must not be treated as established scientific definitions. Each cell requires operational indicators and evidence from individual behaviour and social organisation.

### 2.1 What the matrix is—and is not

- It is a **5 × 2 research design**: five need domains crossed with individual and collective forms.
- It is not a colour-coded Spiral Dynamics classification.
- It is not a mandatory ten-step progression.
- It does not imply that one cell is morally superior to another.
- It does not imply that an individual must satisfy one need before another becomes active.
- It does not imply that a society or AI agent must pass through the cells in a fixed order.

The matrix can be falsified, subdivided, recombined, or replaced if observations do not support it.

### 2.2 Operationalise before interpreting

For each cell, build measurable indicators in at least three domains:

1. **Individual behaviour:** choices, resource allocation, actions, trade-offs, persistence, cooperation, and revealed preferences.
2. **Social organisation:** rules, roles, membership, property/identity mechanisms, coordination, resource distribution, institutional arrangements, and collective outcomes.
3. **Neural / cognitive task:** working-memory operations while a participant processes scenarios designed to instantiate a need domain and beneficiary scope.

Do not infer a need solely from a person's verbal label. A participant may say "security" while their observed choices reveal a different trade-off. Keep self-report, behaviour, social context, and neural data as separate measurement channels.

### 2.3 Individual versus collective is an experimental factor

For a scenario, vary the beneficiary and coordination scope while holding other aspects as constant as possible:

- individual: the consequential state primarily concerns one person or one agent;
- collective: the consequential state primarily concerns a group, institution, or shared system.

This simple distinction is only a starting operationalisation. Some scenarios will have mixed beneficiaries. Record that rather than forcing them into one category.

---

## 3. Product strategy: individual Neurocultivation first

### 3.1 Why start with the individual

Neuroheterarchy depends on understanding how an individual working-memory system operates, what information it can hold, how it updates, and how it coordinates with other systems. A collective protocol cannot be derived reliably by simply multiplying an individual protocol by the number of participants.

The first milestone is therefore a working-memory agent for one user. It must work without EEG. FreeEEG16-alpha2 adds a richer research mode rather than acting as an onboarding requirement.

### 3.2 Meaning of Neurocultivation

Neurocultivation is the product and research framing for individual self-actualization through the development and exploration of cognitive capabilities. "Cultivation" is chosen as a culturally resonant metaphor for an Asian-facing market. It should not be advertised as an established neural mechanism or as proof that one culture uniquely possesses self-actualization.

The product does not prescribe what a user should become. It provides an environment in which the user explores and develops their ability to manage working memory, while the system measures what changes and what does not.

### 3.3 Mass-market and research modes

**Software-only mode (default):**
- the agent estimates working-memory operations from opt-in behavioural observations and brief tasks;
- the generative environment provides immediate task feedback;
- no claim of direct neural monitoring or neurofeedback is made;
- the product is described as a working-memory-aware training / cultivation agent.

**FreeEEG16 research mode (optional):**
- adds the user's 120 pairwise phase-coherence features;
- tests whether neural features improve state estimation or control over the software-only baseline;
- enables contingent neural feedback experiments;
- requires its own signal-quality checks, per-user calibration, and consent.

Use the term **neurofeedback** only when feedback is actually contingent on measured neural signals. Behaviour-only adaptation is not neurofeedback.

---

## 4. Working-memory agent without a device

### 4.1 What the agent can and cannot know

Without neural measurements, the agent cannot directly observe the user's brain or know their working-memory state continuously. It can estimate working-memory-related performance from structured tasks and interaction traces.

Examples of observable evidence:

- accuracy and error type;
- response-time distribution, not just average response time;
- omissions and repetitions;
- whether a user retains earlier constraints after new information arrives;
- whether one item can be updated without losing other items;
- ability to preserve bindings between objects, roles, and contexts;
- ability to keep multiple alternatives active;
- revisions, backtracking, and recovery after interruption;
- performance degradation or recovery as interference and task complexity change.

These observations are not uniquely caused by working memory. They are also affected by attention, fatigue, motivation, language, motor speed, device latency, distraction, stress, familiarity, and strategy. The agent must model these as potential confounds and avoid overclaiming.

### 4.2 Short repeated assessments

Do not rely on one long test or one global score. Use short, repeated, varied tasks embedded naturally in the product. Candidate task families:

1. **Maintenance:** retain a small set of items over a delay.
2. **Updating:** replace one element while preserving the others.
3. **Binding:** retain which feature belongs to which object, role, or condition.
4. **Sequence:** remember and reconstruct temporal order; predict what follows.
5. **Interference control:** preserve relevant information after distracting or competing input.
6. **Branching / counterfactual:** keep two or more possible futures active, update them after new evidence, and retain the history of earlier choices.
7. **Prospective goal maintenance:** preserve a rule or intention while performing intervening actions.

Tasks should have multiple forms and parameters so the agent can distinguish learning a particular game from improvement in the underlying operation.

### 4.3 Natural interaction as an additional observation channel

With explicit user permission, the agent may use its own in-app interaction traces:

- whether the user keeps task constraints in view;
- whether they revisit earlier information;
- how they revise a plan after new conditions;
- whether they lose a previously active goal after switching tasks;
- whether they maintain relationships across multiple steps.

Do not silently monitor all device activity or infer cognitive ability from generic browsing, typing speed, message length, or productivity. Generic interaction traces are weak and confounded. Prefer task-specific observations generated by the agent itself.

### 4.4 State estimator

The agent should maintain a probabilistic, within-person state estimate rather than a fixed label.

Candidate state variables:

```text
WMState_t = {
    maintenance_stability,
    updating_control,
    relational_binding,
    interference_resistance,
    sequence_continuity,
    prospective_horizon,
    alternative_set_maintenance,
    switching_and_recovery,
    uncertainty,
    context_factors
}
```

These are candidate dimensions, not proven independent factors. Their usefulness and separability must be tested. The agent should store distributions or confidence intervals, not a single definitive score.

A hierarchical state-space model is a suitable first research implementation:

- person-level baseline parameters;
- time-varying within-person state;
- task difficulty and task family;
- context variables such as distraction and arousal;
- observation model linking latent state to accuracy, latency, errors, and revisions.

A language model can generate task variants, explain the interface, and summarise patterns. The psychometric estimator should be a separately testable model, not an unconstrained LLM judgement.

### 4.5 Evidence that software-only monitoring is feasible

Repeated smartphone cognitive testing has been studied outside laboratories. A study of 219 adults found strong between-person reliability for average ambulatory working-memory/perceptual-speed scores and measurable within-person variability. A later 14-day study with 190 adults found momentary arousal and distraction associated with performance, supporting contextual measurement rather than interpreting every score change as a change in capacity.

These findings support feasibility, not the claim that passive app telemetry can read working memory. The product should use repeated, structured tasks and context controls.

References:
- [Reliability and Validity of Ambulatory Cognitive Assessments](https://pmc.ncbi.nlm.nih.gov/articles/PMC5690878/) (N=219; smartphone EMA)
- [Contextualized cognition: Clarifying associations between remote unsupervised performance and clinically relevant contextual factors](https://doi.org/10.1080/13854046.2025.2534720) (2025; N=190; 14 days)
- [Digital assessment of working memory and processing speed in everyday life](https://pubmed.ncbi.nlm.nih.gov/31970080/) (feasibility study; N=49)

---

## 5. Real-time Neurocultivation environment

### 5.1 The role of the generative world

The environment is not just a game wrapped around a cognitive test. It is a controlled generative world in which working-memory operations become necessary and observable.

The existing 2D labyrinth is a useful baseline because its state, actions, and outcomes are relatively easy to define. The next environment can introduce partially observable branching futures, return paths, commitments, and consequences that become visible later.

The key distinction:

- a visible 2D maze mainly tests navigation through a known spatial layout;
- a branching scenario world tests maintenance and revision of causal, temporal, and counterfactual models.

Do not assume the second is a better working-memory task until its behaviour and reliability are measured.

### 5.2 Real-time loop

```text
User action / short task response
        ↓
Behavioural observation
        ↓
Working-memory state estimator
        ↓
Uncertainty-aware controller
        ↓
Generative world updates its complexity / available relations
        ↓
Immediate feedback
        ↓
Next observation
```

With FreeEEG16-alpha2, a parallel neural observation path is added:

```text
120 phase-coherence features
        ↓
Signal-quality checks + per-user calibration
        ↓
Neural feature encoder
        ↓
Fusion with behavioural state estimate
        ↓
Test whether neural data adds predictive / control value
```

The controller must not reward a preferred choice or value. It should support controllability, retention, updating, and comparison. Improvement must be assessed separately with independent tests.

### 5.3 Adaptive complexity

The world may adapt:

- number of simultaneously relevant elements;
- number of active alternatives;
- number of relations to preserve;
- delay between introducing information and requiring its use;
- degree of interference;
- length of causal chains;
- availability and cost of revisiting prior states.

Adaptation should use the user's estimated state and uncertainty. Increase difficulty only when the measurement model supports it; do not make a single noisy signal cause abrupt difficulty changes.

---

## 6. Optional neural path: FreeEEG16-alpha2

### 6.1 Known project configuration

Project-provided hardware context:

- 16 active channels in a local array, approximately 26 mm in diameter;
- 4 mm electrode contact diameter;
- ADS131M08 ADC and XIAO ESP32-C6 MCU;
- 120 pairwise phase-coherence values;
- the current design prioritises phase relations rather than raw amplitude as the product output.

The reported working prototype uses gamma control organised around theta in a 2D labyrinth. Treat this as a reproducible engineering observation to document and replicate, not yet as proof of a specific working-memory mechanism.

### 6.2 Neural measurements must be compared against behavioural baselines

Run at least three model conditions:

1. **Behaviour-only:** task observations and context variables.
2. **Neural-only:** neural features without behavioural task context (a diagnostic comparison, not necessarily the desired product).
3. **Fused:** behavioural observations plus neural features.

The key question is incremental validity: does the neural stream improve prediction of working-memory operations or improve real-time control beyond behaviour-only estimation?

Evaluate:
- within-person calibration and repeatability;
- between-session stability;
- transfer to new task variants;
- robustness to artifacts and missing data;
- added predictive value over behaviour alone;
- whether the signal is task-specific, person-specific, or generalisable.

### 6.3 Do not assign semantics to phase features in advance

A phase-coherence pattern is not automatically a representation of a memory item, value, intention, or cognitive stage. Test associations using preregistered tasks and independent behavioural outcomes. Avoid reverse inference from a convenient pattern.

---

## 7. Foundation model: a working-memory-native architecture

### 7.1 Target

Build a model at the intersection of neural foundation models and generative world models, but make explicit working-memory operations the organising principle.

The model should not be judged mainly by total neural hours, token count, or context length. It should be judged by whether it can:

- retain selected content under interference;
- bind content to roles, locations, times, and conditions;
- update one relation without destroying unrelated content;
- maintain multiple hypotheses;
- predict consequences;
- replay and revise temporal sequences;
- transfer these operations to new environments and modalities.

### 7.2 Candidate token: Phase-Relational Token (PRT)

For FreeEEG16-alpha2, one time step can be represented as a graph snapshot with 16 nodes and 120 pairwise relations. Candidate token components:

```text
PRT_t = Encoder(
    relational_snapshot_t,   # 120 pairwise phase-coherence values
    temporal_change_t,       # change from recent state
    prediction_residual_t,   # actual minus predicted relation state
    phase_context_t,          # optional, only if reliably estimated
    signal_quality_t
)
```

Compare:
- raw 120-dimensional relational snapshot;
- temporal difference;
- residual from a learned predictor;
- event-based structural changes;
- phase-relative segmentation with adaptive timing.

Do not assume fixed theta periods or fixed token durations. Rhythms vary and may not be cleanly separable in every recording. First benchmark token stability, information preservation, latency, and task utility.

### 7.3 Working-memory core

Candidate active state:

```text
WorkingMemoryState = {
    active_items,
    bindings,
    temporal_relations,
    causal_relations,
    active_goals,
    pending_predictions,
    alternatives,
    uncertainty,
    write_gates,
    update_gates,
    retention_gates,
    retrieval_keys,
    episodic_links
}
```

This is a research representation. The implementation may use recurrent state-space models, sparse graph memory, differentiable slots, gated updates, or other mechanisms. Compare architectures rather than selecting one by analogy.

### 7.4 Thousand Brains Theory as an architectural inspiration

Hawkins's Thousand Brains Theory and spatial-temporal hierarchy are the main conceptual inspiration for the future model of multiple concurrent world models and shared reference frames. They should be treated as a theory to operationalise and test, not as a ready-made validated implementation of working memory.

Possible implementation questions:

- Can several relatively independent model columns maintain partial models of the same situation?
- What reference frame lets them align spatial, temporal, causal, and role-based information?
- How do partial models negotiate disagreement?
- How are predictions combined without collapsing meaningful alternatives prematurely?
- How does a higher-level context change lower-level active models?

### 7.5 Candidate model families to compare

- recurrent / state-space architectures for continuous temporal dynamics;
- graph neural networks for relational neural tokens;
- sparse distributed representations and sequence memory inspired by HTM;
- gated recurrent memory and explicit write/erase mechanisms;
- Transformers as a baseline and as components, not automatically the whole architecture;
- generative transition models for the external world.

No architecture wins by theoretical resemblance. Compare on preregistered behavioural, neural, latency, and transfer benchmarks.

---

## 8. Value-evolution experiment

### 8.1 Research question

Can the proposed five-need × individual/collective matrix be identified in behaviour and social organisation, and are there reliable neural/cognitive signatures of working-memory operations when people compare scenarios instantiating its different cells?

A second question: does Neurocultivation training change working-memory operations in a way that transfers to value-comparison tasks, without biasing participants toward any particular cell or choice?

### 8.2 Scenario construction

Create a balanced scenario bank crossing:

- five need domains;
- individual and collective beneficiary/coordination scope;
- low and high information load;
- low and high uncertainty;
- reversible and costly-to-reverse decisions;
- immediate and delayed consequences.

Use matched scenarios where possible: preserve causal structure while changing the need domain or individual/collective scope. This helps separate the value-related manipulation from ordinary task complexity.

Scenarios should reveal consequences progressively. At the start, the participant may not know which need domain or value conflict will become relevant. This permits testing whether working memory retains earlier choices, conditions, and future possibilities as meaning emerges over time.

### 8.3 What to measure

**Behavioural:**
- choice and choice revision;
- response latency and confidence;
- retention of previously revealed constraints;
- preservation of alternative futures;
- accuracy of predicted consequences;
- willingness and ability to revisit prior choices;
- what costs the participant accepts to preserve a state;
- consistency across matched scenarios.

**Cognitive / working-memory:**
- maintenance;
- updating;
- relational binding;
- interference resistance;
- prospective horizon;
- counterfactual maintenance;
- recovery after switching.

**Neural:**
- whether neural features distinguish task operations;
- whether neural features predict individual differences or within-person state changes;
- whether they add predictive value beyond behavioural data;
- whether patterns generalise across scenarios and sessions.

**Social:**
- real group coordination and decisions;
- roles, rules, resource sharing, participation, and collective outcomes;
- whether individual preferences predict group structures, or whether group processes produce patterns not predictable from individual preferences alone.

### 8.4 Falsifiable alternatives

Do not assume the ten cells are ten independent latent factors. Compare at least:

- Model A: ten distinguishable cells;
- Model B: five need domains plus one individual/collective factor and interactions;
- Model C: need domains form a continuous, overlapping value space;
- Model D: fewer than five need dimensions explain the data;
- Model E: the proposed categories do not generalise across tasks or cultures.

Use exploratory analysis for hypothesis generation and independent confirmatory samples for testing. Measure reliability, convergent validity, discriminant validity, and predictive validity. Publish null and contradictory results.

### 8.5 No fixed developmental ladder

Longitudinal studies can examine how the observed configurations change within individuals, groups, and institutions. Do not assume every person or society traverses the matrix in a fixed order. The research question is what patterns occur, under which conditions, and whether they are stable, reversible, or culturally variable.

### 8.6 Why social data are required

An individual EEG recording cannot establish a collective value or a group-level working-memory process. Collective constructs require group tasks and social outcomes. Existing collective-intelligence research shows that group performance depends on collaboration processes and is not reducible to the skills of individual members alone.

Reference: [Quantifying collective intelligence in human groups](https://pmc.ncbi.nlm.nih.gov/articles/PMC8166150/) — meta-analysis of 22 studies, 5,279 participants, and 1,356 groups.

---

## 9. Neurocultivation first; Neuroheterarchy later

### 9.1 Neurocultivation: individual self-actualization

First product and first research protocol:

- individual working-memory agent;
- software-only mode for mass adoption;
- optional FreeEEG16 research mode;
- generative environment with immediate feedback;
- independent pre/post assessment and transfer tests;
- no moral ranking or prescribed developmental stage.

The term "cultivation" translates the product concept into a vocabulary that may be legible to the intended Asian audience. Product positioning must remain distinct from scientific claims.

### 9.2 Neuroheterarchy: collective self-actualization

Neuroheterarchy is a later research programme. Its intended basis is a model of working memory and world representation inspired by Thousand Brains Theory and spatial-temporal hierarchy.

The protocol is not yet known. It should be derived experimentally from individual and group research:

1. model individual working-memory states;
2. place multiple individuals/agents in shared tasks;
3. vary information sharing, role assignment, common reference frames, and autonomy;
4. measure whether group memory and performance emerge from coordination;
5. test whether heterarchical organisation improves some outcomes, worsens others, or is context-dependent.

Do not presume heterarchy is always superior. The research question is when and how it emerges and what kinds of tasks it supports.

---

## 10. Evaluation and controls

### 10.1 Software-only agent

- test-retest reliability of each estimated dimension;
- calibration and uncertainty quality;
- prediction of performance on held-out task variants;
- sensitivity to fatigue, distraction, arousal, and device latency;
- within-person versus between-person validity;
- user burden, completion rate, and engagement;
- privacy, data minimisation, and transparent consent.

### 10.2 Neural extension

Compare behaviour-only, neural-only, and fused models. Test whether FreeEEG16 adds incremental predictive validity and improves closed-loop control. Use signal-quality thresholds, per-user calibration, repeat sessions, and held-out task variants.

### 10.3 Training effect

Use active controls and, where neural feedback is tested, contingent versus non-contingent/sham feedback conditions. Assess:

- trained-task improvement;
- near transfer to untrained WM tasks;
- far transfer to independent real-world tasks;
- retention after training ends;
- whether any benefit depends on baseline state or context.

Do not infer general intelligence improvement from game performance. A 2024 second-order meta-analysis of working-memory interventions in healthy adults reported a small average improvement (SMD 0.335), with limited evidence for major real-world transfer. This makes independent transfer tests essential.

Reference: [Examining Working Memory Training for Healthy Adults—A Second-Order Meta-Analysis](https://pubmed.ncbi.nlm.nih.gov/39590641/).

---

## 11. Suggested implementation roadmap

### Phase 1 — Device-free measurement agent

- build a short adaptive task battery;
- collect accuracy, latency, errors, revisions, and context factors;
- implement a within-person latent state estimator;
- expose uncertainty rather than a single score;
- validate against established working-memory tasks;
- no claims of neural measurement or neurofeedback.

### Phase 2 — Neurocultivation environment

- use the existing 2D labyrinth as a baseline;
- add branching, partial observability, delayed consequences, and revisitable paths;
- adapt the world using the agent's WM estimate;
- test whether users can learn controllable operations and whether performance transfers.

### Phase 3 — FreeEEG16-alpha2 integration

- add the 120 phase-coherence stream;
- implement PRT baselines;
- compare snapshot, difference, residual, and event-based tokens;
- test behavioural-only versus neural-fused estimation;
- preserve the existing gamma-on-theta controller as a reproducible benchmark.

### Phase 4 — Value-evolution task bank

- implement matched scenarios for five need domains × individual/collective scope;
- measure choices, retained constraints, revisions, and costs;
- test whether the proposed 10-cell structure is supported;
- collect social/group-level data separately.

### Phase 5 — Working-memory foundation model

- pretrain neural representation and memory operations across tasks and modalities;
- test recurrent, state-space, graph, sparse-memory, HTM-inspired, and Transformer baselines;
- evaluate transfer of WM operations, not just neural-token prediction;
- make active working memory an explicit internal state.

### Phase 6 — Neuroheterarchy research

- create multi-person and multi-agent tasks;
- test shared memory, distributed models, roles, reference frames, and coordination;
- derive collective protocols from evidence rather than extrapolating from individual training.

---

## 12. Initial repository structure

```text
neurocultivation/
├── README.md
├── docs/
│   ├── research_ontology.md
│   ├── working_memory_constructs.md
│   ├── value_evolution_experiment.md
│   ├── neural_measurement_protocol.md
│   └── privacy_and_consent.md
├── agent/
│   ├── task_scheduler/
│   ├── behavioural_observer/
│   ├── wm_state_estimator/
│   ├── uncertainty_model/
│   └── user_profile/
├── tasks/
│   ├── maintenance/
│   ├── updating/
│   ├── binding/
│   ├── sequence_replay/
│   ├── interference/
│   └── counterfactual_branches/
├── world/
│   ├── labyrinth/
│   ├── trolley_progress/
│   └── value_scenarios/
├── neural/
│   ├── freeeeg16_adapter/
│   ├── signal_quality/
│   ├── phase_relational_token/
│   └── fusion_model/
├── wm_core/
│   ├── recurrent_state/
│   ├── bindings/
│   ├── update_gates/
│   ├── replay/
│   └── graph_memory/
├── value_evolution/
│   ├── five_needs/
│   ├── individual_collective/
│   ├── scenario_generator/
│   └── analysis/
└── evaluation/
    ├── psychometrics/
    ├── transfer/
    ├── ablations/
    └── reproducibility/
```

---

## 13. Research references and starting points

### Working memory and neural dynamics

- Wolman et al. (2024), [Repertoire of timescales in uni- and transmodal regions mediate working memory capacity](https://doi.org/10.1016/j.neuroimage.2024.120602). Working memory relates to distributed neural networks and multiple timescales; do not reduce it to one frequency or one region.
- [Reliability and Validity of Ambulatory Cognitive Assessments](https://pmc.ncbi.nlm.nih.gov/articles/PMC5690878/). Smartphone-based repeated working-memory/perceptual-speed assessment.
- [Contextualized cognition (2025)](https://doi.org/10.1080/13854046.2025.2534720). Remote assessments and momentary context, including arousal and distraction.

### Needs and the Maslow framework

- Tay & Diener (2011), [Needs and subjective well-being around the world](https://doi.org/10.1037/a0023779). Data across 123 countries; need fulfilment is associated with well-being, and specific associations are not simply dependent on a strict order.
- Rojas, Méndez & Watkins-Fassler (2023), [The hierarchy of needs: empirical examination of Maslow's theory and lessons for development](https://doi.org/10.1016/j.worlddev.2023.106185). Tests sequential satisfaction and argues for an integrated rather than strictly sequential view.

### Collective cognition

- Riedl et al. (2021), [Quantifying collective intelligence in human groups](https://pmc.ncbi.nlm.nih.gov/articles/PMC8166150/). Meta-analysis across groups; collaboration processes contribute to collective intelligence beyond individual skill.
- Kameda, Toyokawa & Tindale (2022), [Information aggregation and collective intelligence beyond the wisdom of crowds](https://doi.org/10.1038/s44159-022-00054-y). Review of information aggregation, division of cognitive labour, and social coordination.

### Working-memory training

- [Examining Working Memory Training for Healthy Adults—A Second-Order Meta-Analysis](https://pubmed.ncbi.nlm.nih.gov/39590641/). Reports a small average improvement; real-world transfer should be independently tested.

---

## 14. Product definition in one paragraph

**Neurocultivation is an adaptive agent for modelling and developing an individual's working-memory operations.** It works without a neurodevice by repeatedly observing performance in short tasks and a generative world, maintaining an uncertainty-aware individual model, and providing immediate adaptive feedback. FreeEEG16-alpha2 optionally adds neural measurements to test whether phase-relational features improve that model and enable genuine neurofeedback. The research programme uses this individual foundation to investigate a falsifiable five-needs × individual/collective ontology in behaviour, brain dynamics, and society. Neuroheterarchy is the later collective self-actualization programme, to be derived from evidence about individual working memory and group coordination—not assumed in advance.

## 15. What would falsify or force revision of the project?

- The proposed five need domains cannot be reliably distinguished in measured behaviour or social data.
- The individual/collective distinction does not form a stable factor or useful interaction.
- The ten cells fail to generalise across scenario variants or cultures.
- The agent's working-memory estimates do not predict held-out task performance better than simple baselines.
- Repeated tasks are too burdensome or do not provide reliable within-person estimates.
- FreeEEG16 features do not add useful information beyond behavioural observations.
- Neural control is not reproducible across sessions or does not outperform non-contingent feedback.
- Training improves only the game and fails to transfer to independent working-memory tasks.
- Group-level coordination is not improved by the proposed heterarchical mechanisms.

A result that contradicts the ontology or architecture is not a product failure to hide. It is a scientific result that should change the model.
