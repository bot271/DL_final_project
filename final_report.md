# From Tool-Augmented Language Models to Deliberate Reasoning: A Mathematical Perspective on AI Agent Architectures

## 1. Introduction

Large language models are, at their core, autoregressive token generators. Given an input sequence $x$, the model defines a joint distribution over outputs $y$ via the factorization:

$$p_\theta(y \mid x) = \prod_{t=1}^{T} p_\theta(y_t \mid x, y_{<t})$$

where $\theta$ denotes the model parameters. Training minimizes the cross-entropy loss:

$$\mathcal{L}_{\text{LM}}(\theta) = -\mathbb{E}_{(x,y) \sim \mathcal{D}} \left[ \sum_{t=1}^{T} \log p_\theta(y_t \mid x, y_{<t}) \right]$$

This defines a **single-path** generative process: at each step, the model samples the next token conditioned on all previous tokens, proceeding left-to-right with no capacity for (a) accessing external computation, (b) deliberating over alternative reasoning paths, or (c) structured problem decomposition. Yet many real-world tasks -- solving multi-step math problems, writing coherent code, planning a sequence of actions -- require exactly these capabilities.

This report examines three papers that address these gaps, each adding a new dimension to what a language model can do:

1. **Toolformer** (Schick et al., 2023) addresses gap (a) by teaching language models to *decide when and how to call external tools* -- calculators, search engines, QA systems -- via a self-supervised loss-based filtering mechanism.

2. **Tree of Thoughts** (Yao et al., 2023) addresses gap (b) by replacing single-path generation with *heuristic tree search* over intermediate reasoning steps ("thoughts"), enabling deliberation, lookahead, and backtracking.

3. **SWE-bench** (Jimenez et al., 2024) addresses gap (c) in the evaluation dimension, constructing a benchmark of real-world software engineering problems that test whether composable agent capabilities can solve tasks requiring long-context reasoning, code modification, and multi-file coordination.

The narrative arc connects these contributions: Toolformer augments the language model with external computation, Tree of Thoughts adds structured reasoning over alternatives, and SWE-bench measures whether these capabilities compose to solve tasks of genuine real-world complexity.

---

## 2. Toolformer: Learning Tool Use via Loss-Based Filtering

### 2.1 Problem Formulation

Let $\mathcal{M}$ be a language model with parameters $\theta$ over vocabulary $\mathcal{V}$. We wish to extend $\mathcal{M}$ so that it can incorporate calls to a set of external APIs $\mathcal{A} = \{\text{QA}, \text{Calculator}, \text{Search}, \text{MT}, \text{Calendar}\}$ during text generation. An API call $c_i$ at position $i$ consists of an API identifier and arguments, and returns a result $r_i$.

The augmented text with an API call inserted at position $i$ becomes:

$$x^* = x_{1:i-1}, \langle\text{call}\rangle, c_i, \langle\text{result}\rangle, r_i, \langle\text{/call}\rangle, x_{i:n}$$

At inference, when $\mathcal{M}$ generates a $\langle\text{call}\rangle$ token, the appropriate API is executed externally and its result is fed back into the model for continued decoding. The key challenge is: *which API calls should the model learn to make, and where?*

### 2.2 The Loss-Based Filtering Criterion

Toolformer's central insight is to use the language model's own predictive uncertainty as a self-supervised criterion for tool selection. The mechanism has three stages:

**Stage 1: Sampling candidates.** Given a dataset of plain texts, a few-shot prompt encourages $\mathcal{M}$ to annotate texts with potential API calls. For each position $i$, the model computes the probability $p_\theta(\langle\text{call}\rangle \mid x_{1:i})$ of initiating an API call. Positions above a threshold are retained, and up to $m$ candidate calls are sampled.

**Stage 2: Execution.** Each candidate API call $c_i$ is executed to obtain its result $r_i$.

**Stage 3: Filtering.** This is the core mathematical contribution. For each candidate API call at position $i$ with result $r_i$, Toolformer computes a *weighted cross-entropy loss* over the future tokens:

$$\mathcal{L}_i(z) = -\sum_{j=i}^{n} w_{j-i} \log p_\mathcal{M}(x_j \mid z, x_{1:j-1})$$

where $z$ is the prefix inserted at position $i$, and $w_{j-i}$ are exponential decay weights that give more importance to near-future tokens.

Two losses are computed:

- **Loss with API result** (the model sees both the call and its output):

  $$\mathcal{L}_i^+ = \mathcal{L}_i(\text{concat}(c_i, r_i))$$

- **Loss without API result** (the model sees either nothing, or the call with an empty response):

  $$\mathcal{L}_i^- = \min\left(\mathcal{L}_i(\epsilon),\; \mathcal{L}_i(\text{concat}(c_i, \epsilon))\right)$$

  The minimum over two alternatives ensures the call is retained only if the *result* $r_i$ is helpful -- not merely the presence of an API call token.

**The filtering criterion:** An API call candidate is kept if and only if:

$$\mathcal{L}_i^- - \mathcal{L}_i^+ \geq \tau_f$$

where $\tau_f$ is a filtering threshold. In words: the API call is useful if seeing its result reduces the model's predictive loss on subsequent tokens by at least $\tau_f$.

This is a self-supervised criterion -- it requires no human annotation. The language model serves as its own judge of tool utility. Interpreted information-theoretically, the criterion selects API calls that maximally reduce the model's expected surprise about future tokens:

$$c_i^* = \arg\max_{c \in \text{Candidates}} \left[\mathcal{L}_i^- - \mathcal{L}_i(\text{concat}(c, r_c))\right]$$

This connects to the *expected improvement* acquisition function in Bayesian optimization -- the tool call that maximizes expected loss reduction is selected. It also relates to *curriculum learning* (Bengio et al.): the filtered dataset $\mathcal{C}^*$ presents the model with examples where tools are genuinely informative, effectively teaching a curriculum of tool-use competence rather than flooding it with unhelpful API calls.

### 2.3 Fine-Tuning Objective

After filtering, the remaining API calls are interleaved with the original texts to form an augmented dataset $\mathcal{C}^*$. The model is fine-tuned using the standard language modeling objective:

$$\mathcal{L}_{\text{finetune}}(\theta) = -\sum_{(x^*, y) \in \mathcal{C}^*} \sum_{t} \log p_\theta(y_t \mid x^*, y_{<t})$$

Crucially, since $\mathcal{C}^*$ has the same content distribution as the original corpus $\mathcal{C}$ (only API call tokens are inserted, not new content), the fine-tuned model retains its base language modeling ability. This is verified empirically: Toolformer's perplexity on WikiText (10.3) is comparable to the baseline GPT-J (10.2).

### 2.4 Results and Scaling Laws

Toolformer (GPT-J, 6.7B) achieves dramatic improvements on tasks requiring external computation:

- **Factual knowledge (LAMA):** 33.8 / 11.5 / 53.5 on SQuAD / Google-RE / T-REx, exceeding GPT-3 (175B) at 26.8 / 7.0 / 39.8.
- **Mathematics:** 40.4 on ASDiv (vs. GPT-J's 7.5 and GPT-3's 14.0), with the calculator invoked for 97.9% of examples.
- **Question answering:** 26.3 on Web Questions, approaching GPT-3's 29.0.

A critical finding concerns scaling. Toolformer evaluates models at 125M, 355M, 775M, and 6.7B parameters. The ability to leverage tools **emerges discontinuously at approximately 775M parameters**: smaller models show negligible benefit from tool use, while at 775M and above, Toolformer significantly outperforms the base model. This suggests that tool use is an *emergent capability* that requires sufficient model capacity to coordinate between generation and external computation.

**Since publication:** Tool use has evolved into a central capability of modern agentic systems, with subsequent work (Gorilla, ToolLLM) scaling to thousands of APIs, and contemporary models achieving reliable tool chaining -- addressing Toolformer's primary architectural limitation.

### 2.5 Limitations

Despite its successes, Toolformer has several structural limitations:

- **No tool chaining:** API calls for each tool are generated independently, so the model cannot use the output of one tool as the input to another.
- **No interactivity:** The model cannot reformulate search queries or browse multiple results -- it makes a single call per position.
- **Sample inefficiency:** Processing over a million documents yields only a few thousand useful calculator API calls.
- **No cost awareness:** The filtering criterion does not account for the computational cost of API calls.

---

## 3. Tree of Thoughts: Deliberate Reasoning as Heuristic Search

### 3.1 Formal Problem Setup

Tree of Thoughts (ToT) replaces the single-path autoregressive generation of language models with a structured search process. The key idea is to frame problem-solving as search over a tree $\mathcal{T} = (\mathcal{S}, \mathcal{E})$ where:

- $\mathcal{S}$ is the set of **states**. Each state $s = [x, z_1, \ldots, z_i]$ consists of the input $x$ and a sequence of "thoughts" $z_1, \ldots, z_i$ generated so far. A thought $z_j$ is a coherent unit of text -- a word, a line of equation, or a paragraph -- chosen to be small enough for diverse sampling but large enough for evaluation.
- $\mathcal{E}$ is the set of **edges**, generated by a **thought generator** $G(p_\theta, s, k)$ that produces $k$ candidate next thoughts from state $s$.

To contrast with Chain of Thought (CoT), consider the generation process:

$$\text{CoT:} \quad [z_1, \ldots, z_n, y] \sim p_\theta(\cdot \mid x) \quad \text{(single path, sequential)}$$

$$\text{ToT:} \quad \mathcal{S}_t = \bigl\{[s, z] \mid s \in \mathcal{S}_{t-1},\; z \in G(p_\theta, s, k)\bigr\} \quad \text{(tree, multi-path)}$$

CoT is a special case of ToT where the tree has depth 1 and breadth 1 -- a degenerate tree that is simply a chain.

### 3.2 The State Evaluator as Heuristic Function

A search algorithm requires a heuristic to guide exploration. ToT's novelty is using the language model itself as a **deliberative heuristic** via a **state evaluator** $V(p_\theta, \mathcal{S})$:

$$V: \mathcal{S} \to \mathbb{R} \quad \text{or} \quad V: \mathcal{S} \to \{\text{sure, likely, maybe, impossible}\}$$

Two evaluation strategies are used:

1. **Value prompting:** The LM evaluates each state independently by being prompted to assign a scalar score or categorical label. For instance, in Game of 24, the model classifies a partial equation as "sure" (can reach 24), "likely", "maybe", or "impossible."

2. **Vote prompting:** Given a set of states, the LM is prompted to vote on which is most promising. This is useful when states are easier to compare than to evaluate absolutely.

This is novel compared to prior search heuristics: DeepBlue's evaluation function was hand-programmed, AlphaGo's value network was trained via self-play reinforcement learning. ToT's heuristic is *flexible and zero-shot* -- it requires no domain-specific engineering or training, only a well-designed prompt.

### 3.3 Search Algorithms

ToT supports two search strategies, chosen based on problem structure.

**ToT-BFS (Breadth-First Search):** Maintains the $b$ most promising states at each level.

```
Input: x, p_θ, G, k, V, T, b
S₀ = {x}
For t = 1, ..., T:
    S'ₜ = {[s, z] | s ∈ S_{t-1}, z ∈ G(p_θ, s, k)}     // expand
    v = V(p_θ, S'ₜ)                                      // evaluate
    Sₜ = argmax_{S ⊆ S'ₜ, |S|=b} Σ_{s∈S} v(s)          // select top-b
Return G(p_θ, argmax_{s∈S_T} V(p_θ, {s}), 1)            // sample final output
```

**ToT-DFS (Depth-First Search):** Explores the most promising state first, pruning subtrees deemed impossible, backtracking when needed.

```
Input: s, t, p_θ, G, k, V, T, v_th
If t > T: record output G(p_θ, s, 1)
For s' ∈ G(p_θ, s, k) [sorted by V(p_θ, {s'})(s')]:
    If V(p_θ, {s'})(s') > v_th:    // pruning threshold
        DFS(s', t+1)
```

The choice between BFS and DFS depends on the tree's structure: BFS is preferred for shallow trees (depth $\leq 3$), while DFS is better suited for deeper trees where pruning dramatically reduces the search space.

### 3.4 Complexity Analysis

The computational cost of each approach, measured in number of LM forward passes:

| Method | Complexity | Notes |
|--------|-----------|-------|
| Standard LM | $O(T)$ | $T$ token generation steps |
| Chain of Thought | $O(T)$ | Sequential thought generation |
| CoT Self-Consistency | $O(k \cdot T)$ | $k$ independent chains |
| ToT-BFS | $O(T \cdot b \cdot (k + b \cdot C_V))$ | $C_V$ = cost per evaluation |
| ToT-DFS (no pruning) | $O(k^T)$ | Exponential in depth |
| ToT-DFS (with pruning) | $O(k^T \cdot \alpha^T)$ | $\alpha \in (0,1)$ = fraction surviving pruning |

The key trade-off is explicit: ToT trades *compute* (more LM calls) for *accuracy* (exploration + backtracking). The effectiveness of pruning determines whether DFS is tractable. Empirically, on Mini Crosswords, ToT without pruning achieves 41.5% word accuracy, while with pruning it reaches 60% -- the evaluator both guides search *and* cuts the effective branching factor.

For Game of 24, ToT-BFS with $b=5$ costs approximately \$0.74 per case (at GPT-4 API pricing), compared to \$0.0047 for a single CoT. However, ToT achieves 74% success vs. CoT's 4%, meaning the cost per *solved* instance is actually lower for ToT.

**Connection to classic ideas:** ToT-BFS generalizes *beam search* -- the standard decoding strategy in neural machine translation -- from token-level to thought-level. Instead of keeping the top-$b$ token sequences, it keeps the top-$b$ reasoning paths. The evaluator $V$ plays the role of a *value function* in reinforcement learning (predicting expected future reward from a state) and a *heuristic function* in A* search (estimating distance to the goal).

### 3.5 Dual-Process Theory Connection

ToT draws on the dual-process theory of human cognition (Kahneman, 2011):

- **System 1** (fast, automatic, associative): Standard autoregressive LM generation -- token-by-token, no deliberation, no lookahead.
- **System 2** (slow, deliberate, logical): ToT search -- maintains multiple alternatives, evaluates progress, backtracks from dead ends.

Mathematically, System 1 is *model-free* (directly mapping context to next-token distribution), while System 2 is *model-based* (planning with an internal model). The remarkable property of ToT is that the same language model $p_\theta$ serves both roles: it generates candidate thoughts (System 1) and evaluates their quality (System 2). This is a form of *metacognition* -- the model reasoning about its own reasoning.

### 3.6 Empirical Results

- **Game of 24:** GPT-4 + ToT achieves 74% vs. CoT's 4%. Error analysis reveals ~60% of CoT samples fail after the first three words, confirming the brittleness of left-to-right decoding on tasks requiring planning.
- **Creative Writing:** ToT improves GPT-4 coherency from 6.93 (CoT) to 7.56. Human evaluators prefer ToT over CoT in 41/100 pairs vs. 21/100.
- **Mini Crosswords:** ToT solves 20% of puzzles (4/20) vs. CoT's 1%. Without backtracking, this drops to 5%, confirming that the ability to revise decisions is essential.

**Since publication:** The Tree of Thoughts framework has inspired a family of search-based reasoning methods -- Graph of Thoughts generalizes the tree to a DAG for merging and revisiting ideas, and LLM-as-a-Judge evaluation pipelines now use the same self-evaluation principle at scale. The core insight -- that deliberate search over reasoning paths systematically outperforms single-path generation -- has become standard in modern agent architectures.

**Limitations:** ToT's primary cost is computational: it requires 5-100x more LM calls than single-path methods, making it expensive for production use. The state evaluator $V$ is imperfect -- on Mini Crosswords, GPT-4 occasionally misclassifies valid but obscure words as "impossible," causing premature pruning. And ToT operates entirely in thought space without the ability to execute code or interact with external environments.

---

## 4. SWE-bench: Evaluating Agent Capabilities on Real-World Tasks

### 4.1 Task Formalization

SWE-bench frames software engineering as a structured prediction problem. Given a codebase $C$ (a set of source files) and an issue description $I$ (natural language text), the agent must produce a patch $P$ (a set of line-level edits):

$$f: (C, I) \mapsto P$$

A patch $\hat{P}$ is a **successful resolution** if and only if:

$$\text{resolution}(\hat{P}) = \mathbb{I}\bigl[\forall t \in T_{\text{FTP}}: \text{pass}(t, C + \hat{P}) \;\wedge\; \forall t \in T_{\text{PTP}}: \text{pass}(t, C + \hat{P})\bigr]$$

where:
- $T_{\text{FTP}}$ (fail-to-pass tests): tests that fail on the original codebase $C$ but pass after applying the reference (gold) patch.
- $T_{\text{PTP}}$ (pass-to-pass tests): tests that pass on $C$ and must continue to pass to ensure no regression.

This is a **strict** evaluation: partial credit is not awarded. Every test in both categories must pass.

### 4.2 Dataset Construction: A Three-Stage Pipeline

SWE-bench's construction pipeline can be formalized as a sequence of set operations, progressively filtering from $\sim$90,000 PRs to 2,294 validated task instances.

**Stage I -- Repository Selection & Scraping:** From the top 5,000 most downloaded PyPI packages, select 12 repositories satisfying quality criteria (open-source license, active maintenance, test coverage). Scrape all PRs via the GitHub API:

$$\mathcal{R} = \{r_1, \ldots, r_{12}\}, \qquad \mathcal{PR}_{\text{total}} = \bigcup_{r \in \mathcal{R}} \text{PRs}(r) \approx 90{,}000$$

**Stage II -- Attribute-Based Filtering:** Select PRs satisfying three criteria:

$$\mathcal{PR}_{\text{candidates}} = \Bigl\{pr \in \mathcal{PR}_{\text{total}} \;\Big|\; \text{Merged}(pr) \;\wedge\; \text{ResolvesIssue}(pr) \;\wedge\; \text{ModifiesTests}(pr)\Bigr\}$$

This reduces to $\sim$11,407 candidates. The ModifiesTests criterion ensures each PR introduces at least one new test, enabling execution-based validation.

**Stage III -- Execution-Based Validation:** For each candidate, verify in an isolated virtual environment:

$$\mathcal{PR}_{\text{final}} = \Bigl\{pr \in \mathcal{PR}_{\text{candidates}} \;\Big|\; \exists\, t \in T(pr): \text{status}(t, C) = \text{FAIL} \;\wedge\; \text{status}(t, C + P_{\text{gold}}) = \text{PASS}\Bigr\}$$

The existence of at least one fail-to-pass test ensures non-triviality. Final count: 2,294 task instances across 12 repositories.

Key statistics (mean / max per instance):

| Metric | Mean | Max |
|--------|------|-----|
| Issue text length | 195 words | 4,477 words |
| Codebase files | 3,010 | 5,890 |
| Codebase lines | 438K | 886K |
| Gold patch lines edited | 32.8 | 5,888 |
| Gold patch files edited | 1.7 | 31 |
| Total tests | 120.8 | 9,459 |

### 4.3 Why Is SWE-bench Hard? A Combinatorial and Information-Theoretic Analysis

SWE-bench remains largely unsolved. At the time of the paper's publication, even Claude 3 Opus resolved only 3.79% of issues with BM25 retrieval. The difficulty arises from three sources.

**Combinatorial explosion of the patch space.** A patch involves edits across multiple files (mean 1.7), affecting multiple functions and classes, with an average of 32.8 lines changed. The search space of possible patches is exponential:

$$|\mathcal{P}| \approx \prod_{f \in C_{\text{relevant}}} |\text{Edits}(f)|^{L_f}$$

where $C_{\text{relevant}}$ is the set of relevant files and $L_f$ is the number of editable lines in file $f$. With thousands of files and hundreds of thousands of lines, the space of candidate patches is astronomically large.

**The retrieval bottleneck.** Before the model can reason about a solution, it must identify which files among thousands are relevant. Using BM25 sparse retrieval with a 27,000-token context window:

- BM25 retrieves a superset of the oracle (correct) files in only $\sim$40% of instances.
- In $\sim$50% of instances, BM25 retrieves **none** of the oracle files.
- Performance *decreases* with longer context windows, corroborating the "lost in the middle" phenomenon.

This retrieval failure is catastrophic: if the relevant files are not in context, no amount of reasoning can produce the correct patch.

**Connection to classic ideas:** This is an instance of the *information bottleneck* principle (Tishby et al.): the model must compress thousands of files into a fixed context window of $K$ tokens while preserving the mutual information $I(C_{\text{subset}}; P \mid I)$ between the selected subset and the target patch. BM25 approximates this with keyword matching, but a learned dense retrieval system could potentially preserve more task-relevant information per token.

**The reasoning gap even with perfect retrieval.** When given oracle file selection (the exact files edited by the gold patch), the best model (Claude 2) still resolves only 4.80%. This reveals that the bottleneck is not merely finding the right context -- it is fundamentally about comprehension, reasoning, and code modification.

**Since publication:** The SWE-bench leaderboard has progressed -- models like Claude 3.5 Sonnet have achieved ~10-20% resolution on the full benchmark and ~30%+ on SWE-bench Verified -- demonstrating real progress while confirming that the benchmark remains far from solved.

### 4.4 Connecting Back: What Would It Take to Solve SWE-bench?

The earlier two papers suggest directions:

- **Toolformer-style augmentation:** A code-resolving agent needs tools for code analysis (AST parsing), search (finding relevant symbols), and execution (running tests to validate patches). Toolformer's loss-based filtering could, in principle, teach the model *when* to invoke each tool. However, SWE-bench requires *chaining* tools (analyze $\to$ search $\to$ edit $\to$ test), which Toolformer does not support.

- **ToT-style deliberation:** Generating patches via tree search, where thoughts are candidate edits and the state evaluator runs tests as the heuristic $V(s) = \mathbb{I}[\text{tests pass after } s]$. This replaces the brittle single-attempt patch generation with exploration and backtracking. However, the computational cost would be prohibitive: each state evaluation requires spawning a test runner, and the tree depth (number of edit steps) can be large.

The gap between current performance (3.79%) and oracle-collapsed performance (9.39% with Claude 3 Opus given only the relevant lines) shows that even with perfect retrieval and focused context, the reasoning and generation capabilities remain the limiting factor.

**Limitations:** SWE-bench evaluates only Python repositories, limiting generalizability to other languages and ecosystems. The strict binary evaluation (resolved vs. not resolved) provides no signal about *partial* progress, making it hard to diagnose where models fail. And the benchmark captures only code editing -- it does not test multi-modal reasoning (e.g., issues with embedded images, which appear in ~32% of matplotlib issues).

---

## 5. Synthesis & Future Directions

### 5.1 A Unifying Framework

All three papers can be understood within a single abstract model of an AI agent. Define an agent as a tuple:

$$\text{Agent} = (\mathcal{M}, \mathcal{A}, \mathcal{S}, \pi)$$

where:
- $\mathcal{M} = p_\theta$ is the base language model.
- $\mathcal{A}$ is the action space (API calls in Toolformer, thoughts in ToT, patches in SWE-bench).
- $\mathcal{S}$ is the state space (sequences with tool calls, tree nodes, codebase states).
- $\pi: \mathcal{S} \to \mathcal{A}$ is the policy for selecting actions.

Each paper instantiates a different policy $\pi$:

- **Toolformer:** $\pi(a \mid s) = \mathbb{I}[\mathcal{L}^- - \mathcal{L}^+(a) \geq \tau_f]$ -- a thresholded, loss-based selection rule.
- **ToT:** $\pi(a \mid s) \propto V(s')$ where $s' = \text{transition}(s, a)$ -- a search-guided policy.
- **SWE-bench:** Tests whether $\pi$ generalizes to a domain with combinatorial action spaces and strict evaluation criteria.

### 5.2 Open Mathematical Challenges

**1. Tool selection as a contextual bandit.** At each step, the agent chooses from a set of tools $\mathcal{A}$. The "reward" is the reduction in predictive loss (Toolformer's criterion). This is a contextual bandit where the context is the current text prefix and the arms are tools. Open question: Can we formulate an optimal exploration-exploitation trade-off? Formally, this would require solving:

$$\max_{\pi} \mathbb{E}\left[\sum_{t=1}^{T} r_t(a_t, c_t)\right] \quad \text{where} \quad r_t = \mathcal{L}_t^- - \mathcal{L}_t^+(a_t)$$

subject to a budget constraint on API call costs.

**2. Search pruning as reinforcement learning.** ToT's evaluator $V$ is a zero-shot heuristic via prompting. Can $V$ be trained more effectively using RL, where the reward is task completion? This connects to AlphaGo-style value networks:

$$V_\phi(s) = \mathbb{E}_{\pi}\left[\sum_{t'=t}^{T} \gamma^{t'-t} r_{t'} \;\middle|\; s_t = s\right]$$

where $\phi$ are the parameters of a value network trained to predict eventual task success from state $s$. Training $V_\phi$ would require collecting trajectories of ToT search, which is computationally expensive but potentially much more sample-efficient than the current prompting approach.

**3. Retrieval as mutual information maximization.** The SWE-bench retrieval bottleneck suggests that finding the right context is an information-theoretic optimization problem. Given a codebase $C$ and issue $I$, we seek the minimal subset $C_{\text{subset}} \subset C$ that is maximally informative about the target patch $P$:

$$\max_{C_{\text{subset}} \subset C} I(C_{\text{subset}}; P \mid I) \quad \text{subject to} \quad |C_{\text{subset}}| \leq K$$

where $K$ is the context window constraint. This reframes retrieval from a keyword-matching problem (BM25) to a mutual information maximization problem, potentially addressed by learned dense representations or structured reasoning about code dependencies.

**4. Composition of capabilities.** Can tool use (Toolformer) + deliberate search (ToT) compose to solve SWE-bench-level problems? The answer is not straightforward. If we model each capability as providing a multiplicative improvement factor $\alpha_{\text{tool}}$ and $\alpha_{\text{search}}$ on the base success rate $p_0$, the composed rate might be:

$$p_{\text{composed}} = p_0 \cdot \alpha_{\text{tool}} \cdot \alpha_{\text{search}} \cdot \beta$$

where $\beta \in (0, 1]$ captures interaction effects -- the capabilities may interfere (e.g., tool calls increase context length, degrading reasoning quality) or synergize (test feedback improves search pruning). Understanding $\beta$ theoretically is an open problem.

### 5.3 Where the Field Is Heading

The progression from Toolformer to ToT to SWE-bench sketches a roadmap for AI agent research:

- **Multi-step agents** that combine tools, search, and self-evaluation into a unified reasoning loop, rather than treating each capability in isolation.
- **End-to-end training** with reinforcement learning, replacing the current paradigm of separate prompting-based heuristics with learned policies and value functions.
- **Compositional benchmarks** that test whether agents can combine multiple capabilities (reasoning + tool use + memory) rather than excelling at a single dimension.
- **Theoretical understanding** of when and why search-based reasoning improves over single-path generation. Under what conditions does $V(s)$ provide a sufficiently accurate heuristic to justify the compute cost? What properties of the task determine whether ToT-style deliberation helps?

The central mathematical insight connecting all three papers is that *language models are not just sequence predictors -- they are components of larger optimization processes*. Toolformer optimizes over tool choices by minimizing predictive loss. ToT optimizes over reasoning paths by maximizing a self-evaluation heuristic. SWE-bench measures whether these local optimizations compose into global problem-solving capability. Understanding the relationship between these optimization layers -- and the conditions under which they compose -- is the key open question in building capable AI agents.

---

## References

1. Schick, T., Dwivedi-Yu, J., Dessi, R., Raileanu, R., Lomeli, M., Zettlemoyer, L., Cancedda, N., & Scialom, T. (2023). Toolformer: Language Models Can Teach Themselves to Use Tools. *arXiv preprint arXiv:2302.04761*.

2. Yao, S., Yu, D., Zhao, J., Shafran, I., Griffiths, T. L., Cao, Y., & Narasimhan, K. (2023). Tree of Thoughts: Deliberate Problem Solving with Large Language Models. *Advances in Neural Information Processing Systems (NeurIPS 2023)*. arXiv:2305.10601.

3. Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., & Narasimhan, K. (2024). SWE-bench: Can Language Models Resolve Real-World GitHub Issues? *International Conference on Learning Representations (ICLR 2024)*. arXiv:2310.06770.
