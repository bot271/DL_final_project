# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a deep learning course final project on AI Agents. The deliverable is a blog-style, math-heavy report synthesizing 3 papers:

- **Toolformer** (2302.04761) — Self-supervised tool use via loss-based filtering
- **Tree of Thoughts** (2305.10601) — Deliberate reasoning as heuristic tree search
- **SWE-bench** (2310.06770) — Evaluation of agents on real-world code tasks

## Key Files

- `final_report.md` — The completed report (Markdown with LaTeX math)
- `final_project.pdf` — Course project requirements
- `2302.04761v1.pdf` — Toolformer paper
- `2305.10601v2.pdf` — Tree of Thoughts paper
- `2310.06770v3.pdf` — SWE-bench paper

## Report Structure

1. **Introduction** — LMs as autoregressive generators; three papers presented independently
2. **Toolformer** — Loss-based filtering: L^- - L^+ >= tau_f, scaling laws, links to expected improvement & curriculum learning
3. **Tree of Thoughts** — Tree search (S, E, G, V), BFS/DFS, complexity, dual-process theory, links to beam search & value functions
4. **SWE-bench** — Task formalization, 3-stage pipeline, combinatorial hardness, links to information bottleneck
5. **Future Directions** — Per-paper open challenges: contextual bandit (Toolformer), RL-trained evaluators (ToT), mutual information retrieval (SWE-bench)

Each section includes: SOTA updates (post-publication progress), limitation callouts, and connections to classic deep learning ideas.

## Writing Style

- Math-heavy with formal equations (LaTeX notation)
- Blog-style accessibility with mathematical rigor
- Each section: intuition -> formal math -> interpretation -> narrative connection
- User is a math major — prefers rigorous formulations over hand-wavy explanations
