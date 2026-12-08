<div align="center">

<h1>SwarmEvolve</h1>

<h3>Latent Agent Swarms for Rapid Evolutionary Search</h3>

<p>Qile Jiang and George Em Karniadakis<br><sub>Division of Applied Mathematics, Brown University</sub></p>

<br>

<p>
  <img src="assets/method_overview.gif" alt="Workflow of SwarmEvolve" width="100%">
  <br>
  <sub><i><a href="assets/method_overview.mp4">Step-by-step video with captions (43 s)</a></i></sub>
</p>

<br>

</div>


**SwarmEvolve** is a super fast, low-cost, and capable framework for **LLM-guided evolutionary search**. It solves problems in mathematical discovery and scientific computing by refining and recombining existing programs.

**SwarmEvolve** uses **swarms of open-weight LLM agents**, hundreds of them per round, to reason in latent space. Each swarm studies the problem with a different focus and passes their KV caches to a summarizer agent that writes a new program, so the ideas of different agents combine directly in latent space.

## Results

<p align="center">
  <img src="assets/headline_results.png" alt="Programs evaluated in 60 minutes, mean best score after 15 minutes, and median minutes to reach the 60-minute score of OpenEvolve, with Qwen3 8B" width="100%">
  <br>
  <sub><i>Qwen3 8B, one GPU, 60 minutes per run.</i></sub>
</p>

We compare SwarmEvolve with three open-source frameworks:

- **[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)**: A. Sharma, *OpenEvolve: an open-source evolutionary coding agent*, 2025.
- **[ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)**: R. T. Lange, Y. Imajuku, and E. Cetin, *ShinkaEvolve: Towards Open-Ended and Sample-Efficient Program Evolution*, International Conference on Learning Representations, 2026.
- **[CodeEvolve](https://github.com/inter-co/science-codeevolve)**: H. Assumpção, D. Ferreira, L. Campos, and F. Murai, *CodeEvolve: an open source evolutionary coding agent for algorithmic discovery and optimization*, arXiv:2510.14150, 2025.

On 21 problems from mathematical discovery and scientific computing, with Qwen3 8B, 14B, and 32B on one GPU for 60 minutes per run, SwarmEvolve achieves the highest average score with every model.

<p align="center">
  <img src="assets/main_results.png" alt="Best score within 60 minutes for each problem, framework, and model" width="100%">
  <br>
  <sub><i>Best score within 60 minutes, averaged over three runs. Bold: best; underline: second best.</i></sub>
</p>

## Benchmarks and baselines

- `benchmarks/problems/`: the 21 problems, each with `task.md`, `initial_program.py`, and `evaluator.py`.
- `benchmarks/evaluation.py`: the shared evaluation used to score every framework.
- `benchmarks/calibration/`: expert reference solvers for the scientific-computing problems.
- `baselines/`: OpenEvolve, ShinkaEvolve, and CodeEvolve at the commits used in the paper, with the scripts to run them on the benchmarks (`setup_baselines.sh`, then `run_baseline.sh <framework> <problem> <model>`).

## Code

The SwarmEvolve code will be released soon. For questions or early access, please reach out to the authors.

## FAQ

1. **Latent steps:** I use the same setup as LatentMAS and follow their formulation. In their code, the realignment step (W_a in Eq. 2 of our paper) is optional, and I found it works better turned off. So I use W_a = I and only rescale each hidden state to the mean norm of the input embeddings. With the realignment on, the latent steps can collapse and the summarizer writes broken code.

2. **Speed:** the inference engine is important. Text-based agents usually run on fast vLLM servers, so for a fair comparison the latent agents need the same tricks and infrastructure. Here is what I did. All 450 agents of a round run as one batch, and agents that read the same parent program share one copy of its KV cache through vLLM's paged attention (FlashAttention kernel). The summarizers also decode as one batch with paged KV caches and prompt-lookup speculative decoding, which copies draft tokens from the parent programs in the context. With 14B and 32B-FP8, I also capture the decode steps in CUDA graphs. A plain Hugging Face generate loop will be much slower.

3. **KV transfer:** before you concatenate the caches, rotate each agent's keys by R_delta to their new position (RoPE) and keep the values as they are. Order: problem statement, the 30 kept agents (focus prompt + 40 latent steps each), parent programs, summarizer instruction.

4. **Program repair:** since we run small models, which write many broken programs, I use automatic code repair, as most frameworks do. Before evaluation, I drop duplicate programs, check the syntax, automatically add missing imports of standard packages (numpy, scipy, math and so on) and fix indentation.

5. **Parameter tuning agent:** it is described in the paper but easy to miss. Each round, one agent reads the best program, its evaluation results and a list of all numbers in the code, and proposes one new value for one number (temperature 1.0, up to 24 new tokens). Up to 8 such one-number edits are evaluated per round.

6. **Everything else:** the swarm layout, the summarizer temperatures and the focus prompts are in Appendix C and Supplementary Tables 3 and 4. Some of the prompts are only outlined in the appendix, so feel free to adapt them to the problems you are working on. The 16 math problems use the OpenEvolve problem statements, initial programs and evaluators.
