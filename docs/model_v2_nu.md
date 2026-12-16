# HeteroServe: System Model, Derivations, and Predictions (Phase 1)

> **Superseded (2026-11-25)**: The project's problem and goals follow [HackMD](https://hackmd.io/@vincentCH/rkkw56bpfe); the new version is [model.md](model.md). This document takes the SLO-agnostic saturated throughput ν as its main thread, which does not match HackMD; the original text is kept because P1–P8 were written down before the data (P1, P2, P5, P6 and P7 have been decided; outcomes are noted under each prediction), and the derivations (Sections 2–3) are carried over into the new version. For the current status of each prediction, see model.md Appendix B.

**v2, 2026-11-23**: Revised following an independent review. The review found 4 errors (W1–W4) and 12 gaps; how each item was handled is recorded in [research_log.md](research_log.md).

- All results hold only under the assumptions listed in Section 1.
- The predictions in Sections 5 and 7.3 were written down **before any measurement data existed**, and their criteria are not changed afterward; any change must state its reason in the research log, and the item is then turned into a descriptive result.

Code: [`analysis/upper_bound.py`](../analysis/upper_bound.py); numerical verification: [`analysis/test_upper_bound.py`](../analysis/test_upper_bound.py).

---

## 1. Model and Assumptions

| Symbol | Meaning | Unit |
|---|---|---|
| $g \in \mathcal G$ | GPU type (`rtx5060`, `rtx4090`; Section 7 adds 4090 slices) | |
| $N_g$ | Number of replicas of type $g$ (each replica is a full copy of the model) | count |
| $c \in \mathcal C$ | Request class = (input-length interval, output-length interval) | |
| $p_c$ | Fraction of all requests that belong to class $c$, $\sum_c p_c = 1$ | |
| $\lambda$ | Total arrival rate | req/s |
| $\nu_{g,c}$ | **Saturated throughput** of one $g$ replica serving only $c$ | req/s |
| $\mu_{g,c}$ | Maximum arrival rate at which one $g$ replica serving only $c$, under Poisson arrivals, has an SLO attainment rate $\ge \alpha$ (**SLO capacity**) | req/s |
| $L_g = \sum_c p_c/\nu_{g,c}$ | Time one replica of type $g$ spends processing one "average request" | s |
| $K_g$ | KV cache capacity = `num_gpu_blocks` × `block_size` | tokens |

- $\nu_{g,c} = 0$ means the class cannot be served, for example because it does not fit.
- If a class with $p_c > 0$ has $\nu_{g,c} = 0$, then $L_g = \infty$.

**Assumptions**

- **A1a (time sharing is an upper bound)**
  - Over any interval of length $T$, regardless of the order and mix in which requests arrive, the per-class completion counts $n_c$ of one $g$ replica satisfy $\sum_c n_c/\nu_{g,c} \le T\,(1+o(1))$.
  - **Used in**: all upper bounds (Lemmas 1, 1b, 4).
- **A1b (time sharing is achievable)**
  - For any combination of arrival rates with $\sum_c \lambda_c/\nu_{g,c} < 1$, that replica is stable.
  - **Used in**: the "exactly" and "achievable" statements (Lemma 1b, and the other direction of Lemma 3).
- **Why A1a and A1b may fail**: continuous batching puts prefill-heavy (compute-bound) and decode-heavy (memory-bandwidth-bound) requests into the same batch.
  - When the two are complementary, the mixed throughput is **higher** than time sharing, violating A1a;
  - When long requests fill the KV cache and push out short requests, it is **lower** than time sharing, violating A1b.
  - P3 tests this directly.
- **A1-SLO (heuristic)**
  - If the Poisson mixed arrival rates $\lambda_c$ satisfy $\sum_c \lambda_c/\mu_{g,c} \le 1$, then every class has an SLO attainment rate $\ge\alpha$.
  - **This assumption does not hold even for textbook queues**: in an FCFS M/D/1 queue with two classes with service times 1.0 and 2.5, SLO = sojourn time ≤ 3, and $\alpha = 0.9$, at $\sum\lambda_c/\mu_c = 1$ the long class's attainment rate is only 0.657–0.835 (the review's simulation, re-run and confirmed).
  - So every result built on it (Lemma 2, $\Lambda_{\text{static}}$) is only a reference value and can be used only after passing check C1 in Section 5.
- **A2 (identical within a type, mutually independent)**: GPUs of the same type have the same performance; replicas share no resources. Slicing violates this; see Section 7.
- **A3 (the router knows the class)**: the router can split traffic by class in arbitrary proportions.
  - In practice, at routing time **only the input length is known, not the output length**. So an "achievable" split must merge the classes that have the same input interval and different output intervals (see Corollary 1 and `merge_classes`).
  - The upper bound (Lemma 1) is unaffected, because less information can only make things worse.
- **A5 (class labels)**: the classes of requests are independent and identically distributed and independent of arrival times; the long-run arrival rate of each class exists.

**Not considered in the model**: prefix cache, P/D disaggregation, routing-decision latency, network.

## 2. Formulation

$$
\Lambda^*(\kappa) \;=\; \max_{\lambda,\;y}\ \lambda
$$

$$
\begin{aligned}
&\text{(1)}\quad \textstyle\sum_{g} y_{g,c} = \lambda\, p_c && \forall c \in \mathcal C \\
&\text{(2)}\quad \textstyle\sum_{c} y_{g,c} / \kappa_{g,c} \le N_g && \forall g \in \mathcal G \\
&\text{(3)}\quad y_{g,c} \ge 0,\quad y_{g,c} = 0 \text{ if } \kappa_{g,c} = 0
\end{aligned}
$$

- $y_{g,c}$ (req/s): the traffic of class $c$ assigned to type $g$. The split fraction is $x_{g,c} = y_{g,c}/(\lambda p_c)$.
- (2) is the time budget of type $g$.
- It is solved with two sets of capacities: $\Lambda_{\text{thr}} = \Lambda^*(\nu)$; $\Lambda_{\text{static}} = \Lambda^*(\mu)$ (meaningful only under A1-SLO).
- This is an LP with $|\mathcal G||\mathcal C|+1$ variables and $|\mathcal C|+|\mathcal G|$ constraints, solved with HiGHS (`scipy.optimize.linprog`).

## 3. Structural Results

### Three reference rates

$$
\Lambda_{\text{RR}} = \frac{N_{\text{tot}}}{\max_g L_g}
\;\;\le\;\;
\Lambda_{\text{pool}} = \sum_g \frac{N_g}{L_g}
\;\;\le\;\;
\Lambda_{\text{thr}} = \Lambda^*(\nu)
$$

| Rate | Upper bound for which routers | Where it comes from |
|---|---|---|
| $\Lambda_{\text{thr}}$ | Any router | Lemma 1 |
| $\Lambda_{\text{pool}}$ | Any **class-agnostic** router, including P2C, JSQ, round-robin, random | Lemma 1b |
| $\Lambda_{\text{RR}}$ | **Even-split** routers; it is their stability threshold | Lemma 3 |

Each of the two gaps has a meaning:
- $\Lambda_{\text{pool}}-\Lambda_{\text{RR}}$: the value of **weighting** by GPU speed or of dynamic balancing by queue.
- $\Lambda_{\text{thr}}-\Lambda_{\text{pool}}$: the value of being **class-aware** and exploiting comparative advantage.

**Lemma 1 (any stable router)**

Under A1a, A2, A5, for any router, as long as every request eventually completes and the system is stable (the long-run completion rate equals the arrival rate $\lambda$), $\lambda \le \Lambda_{\text{thr}}$.

*Proof*

1. Let $n_{j,c}(T)$ be the number of class-$c$ requests that replica $j$ completes in $[0,T]$.
2. By A1a, $n_{j,c}(T)/T$ is bounded. Take a convergent subsequence and let $y_{g,c} = \lim\sum_{j\in g} n_{j,c}(T)/T$.
3. By stability and A5, $\sum_g y_{g,c} = \lambda p_c$, i.e., (1) holds.
4. Applying A1a to each replica, summing within each type, and dividing by $T$ gives $\sum_c y_{g,c}/\nu_{g,c}\le N_g$, i.e., (2) holds.
5. Therefore $(\lambda,y)$ is a feasible solution of the LP. ∎

**On SLOs (fixes W1)**: the upper bound above applies only to systems in which "every request eventually completes". If the router may drop requests or hold them indefinitely:

- **Attainment computed per class** (every class must be $\ge\alpha$): the part completed within the SLO must itself satisfy the capacity constraints, so $\alpha\lambda \le \Lambda_{\text{thr}}$, i.e., $\lambda \le \Lambda_{\text{thr}}/\alpha$.
- **Attainment computed over all requests**: **there is no upper bound**.
  - Counterexample: one replica; class S has $\nu=10$, $\mu=8$, $p=0.9$; class L has $\nu=0.1$, $p=0.1$; $\alpha=0.9$.
  - Then $\Lambda_{\text{thr}}=0.917$. But by never serving L, the system can sustain up to $\lambda = 8.89$, which is 9.7 times $\Lambda_{\text{thr}}$.
- **This project's definition**: SLO attainment is **computed per class**, and the router **does not drop requests**.

**Lemma 1b (class-agnostic routers)**

Under A1a, A2, A5, any router whose routing decision does not depend on "the class of the current request" satisfies $\lambda \le \Lambda_{\text{pool}}=\sum_g N_g/L_g$ when stable. Such routers may look at real-time state such as queue length, for example P2C, JSQ, round-robin.

Under A1b, this rate is **achievable**: sending each request to type $g$ with probability $\propto N_g/L_g$ is stable for any $\lambda<\Lambda_{\text{pool}}$.

*Proof*

1. By A5, the class of the current request is independent of the router's state and decisions. So in the long run, the fraction $x_{g,c}$ of class $c$ sent to type $g$ does not depend on $c$; denote it $x_g$, with $\sum_g x_g=1$.
2. By (2), $\lambda x_g L_g \le N_g$.
3. Summing over $g$: $\lambda = \lambda\sum_g x_g \le \sum_g N_g/L_g$.
4. Achievability: let $x_g = (N_g/L_g)/\Lambda_{\text{pool}}$; the load on each type is $\lambda/\Lambda_{\text{pool}} < 1$, which is stable by A1b. ∎

**Lemma 3 (even split)**

A router that splits every request evenly across all $N_{\text{tot}}$ replicas has the stability threshold $\Lambda_{\text{RR}} = N_{\text{tot}}/\max_g L_g$. This includes deterministic round-robin and uniform random, because stability depends only on the long-run fractions.
- Under A1a: $\lambda \le \Lambda_{\text{RR}}$ is a necessary condition.
- Under A1b: $\lambda<\Lambda_{\text{RR}}$ is a sufficient condition.

*Proof*: the long-run arrival rate of each replica is $\lambda/N_{\text{tot}}$, and the load on type $g$ is $(\lambda/N_{\text{tot}})L_g$. ∎

**Note (fixes W2)**: Lemma 3 is only about **stability**, not SLOs. The value obtained by substituting $\kappa=\mu$ is **not** the SLO capacity of round-robin.
- Deterministic round-robin turns a Poisson stream into an Erlang stream, which has lower variability, so its SLO capacity is actually higher than that of uniform random.
- The review's simulation: with 2 M/D/1 replicas, round-robin sustains $1.30\times\Lambda^*(\mu)$ and uniform random $0.996\times$ (re-run and confirmed).

**Lemma 2 (static split under A1-SLO)**

Under A1-SLO, A2, A5, with Poisson total arrivals and $\Lambda_{\text{static}}>0$: let $x^*$ be an optimal solution of LP($\mu$); then for any $\lambda\le\Lambda_{\text{static}}$ the following holds:

> Each class-$c$ request is sent to type $g$ with probability $x^*_{g,c}$, and then sent **uniformly at random** to one replica of that type (round-robin cannot be used, otherwise the stream each replica receives is not Poisson). Then every class has an attainment rate $\ge\alpha$.

*Proof*

1. A randomly split Poisson stream is still a set of independent Poisson streams.
2. The load on each replica is $\sum_c(\lambda p_c x^*_{g,c}/N_g)/\mu_{g,c}\le\lambda/\Lambda_{\text{static}}\le 1$.
3. The claim follows from A1-SLO. ∎

**The role of $\Lambda_{\text{static}}$**: it is only a **reference rate**; it is not an upper bound, nor the best value a static router can reach (round-robin can already exceed it). It also depends on A1-SLO and can be used only after passing check C1. The "ideal upper bound" in Section 5 of the proposal should be changed to $\Lambda_{\text{thr}}$ (any router) and $\Lambda_{\text{pool}}$ (class-agnostic routers).

### Two GPU types: comparative advantage

**Theorem 1 (threshold structure)**

Let $\mathcal G=\{A,B\}$ and $r_c = \kappa_{A,c}/\kappa_{B,c}\in[0,\infty]$, where $r_c = 0$ when $\kappa_{A,c}=0$ (can go only to $B$) and $r_c = \infty$ when $\kappa_{B,c}=0$ (can go only to $A$).

Sort the classes by $r_c$ in descending order (ties in any order); then there exists an optimal LP solution in which:
- a leading segment of classes goes entirely to $A$;
- a trailing segment goes entirely to $B$;
- at most one class is split.

*Proof*

1. Fix $\lambda=\Lambda^*$. The assignment of classes with $r=\infty$ and $r=0$ is forced; after subtracting the time they use, $A$ has remaining capacity $N'_A$ and $B$ has remaining capacity $N'_B$.
2. Feasibility for the remaining classes is equivalent to a fractional knapsack: subject to $A$'s capacity $\sum_c w_c x_c\le N'_A$, maximize "the time saved on $B$" $\sum_c v_c x_c$, where $w_c=\lambda p_c/\kappa_{A,c}$, $v_c=\lambda p_c/\kappa_{B,c}$, and $v_c/w_c=r_c$.
3. Greedy filling in descending order of $r_c$ is optimal, and at most one item is only partially packed (Dantzig 1957). Reason (exchange argument):
   - If $r_i>r_j$, $x_i<1$, $x_j>0$, moving time $\delta$ of $j$ on $A$ to $i$ leaves $A$'s total time unchanged and saves an additional $\delta(r_i-r_j)>0$ on $B$.
4. The threshold solution is still feasible at $\Lambda^*$, so it is also an optimal solution of the max-λ problem. ∎

**Corollary 1 (split based only on input length; fixes W3, W4)**

The output length is not known at routing time. Let $q_{o|i}$ be the fractions of the output intervals within input interval $i$.

- **Merging**: under A1a/A1b, splitting one input interval with a single common fraction is equivalent to a single class with capacity
  $$\kappa_{g,i}=\Big(\sum_o q_{o|i}/\kappa_{g,(i,o)}\Big)^{-1}$$
  (`merge_classes`, verified by test 5).
- **Threshold**: apply Theorem 1 to the merged classes. **If** $r_i=\kappa_{A,i}/\kappa_{B,i}$ is non-decreasing in input length, then "send to $A$ when the input length is $\ge\tau$" (with the one interval on the boundary split proportionally) is optimal among splits based only on input length.
  - This is a sufficient condition, not a necessary one.
- **Why the original statement cannot be used**:
  - If the router knew the output length, the optimal solution would cut one common threshold on the $r$ of all (input, output) classes, i.e., each output interval has its own input threshold $\tau(o)$. A single $\tau$ is in general not optimal: the review's counterexamples lose 8.3% and 10.1%.
  - When $r$ is only "nearly" monotonic, the threshold rule is not necessarily optimal either: the review's counterexample with one order inversion loses 1.4%.

**Computational cost**: `solve_two_types` is $O(|\mathcal C|^2)$ and is used only to verify the LP.

**Numerical verification** (`analysis/test_upper_bound.py`):
- 2000 random instances with two GPU types: the maximum relative difference between the LP and the threshold solution is $5.2\times10^{-14}$.
- 600 instances with 1–4 GPU types, half of them containing 0 capacities; the checks are:
  - the LP solution is feasible and reaches $\lambda$;
  - random splits are all $\le$ LP;
  - the formula of Lemma 3;
  - $\Lambda_{\text{pool}}$ equals the optimum of "the same fraction for every class", and $\Lambda_{\text{RR}}\le\Lambda_{\text{pool}}\le\Lambda_{\text{thr}}$;
  - consistency before and after merging classes;
  - `solve_two_types` rejects 0 capacity.
- Mutation testing: the tests catch each of the following errors:
  - reversed sort order;
  - doubling the budget of some GPU types;
  - treating 0 capacity as available capacity;
  - using min for round-robin;
  - using max for $\Lambda_{\text{pool}}$;
  - using the arithmetic mean when merging.

## 4. Estimating Parameters from Measurements (fixed in advance, not changed afterward)

- **$K_g$**: `num_gpu_blocks` × `block_size` in `_meta.json`.
- **$\hat\nu_{g,c}$**: closed-loop sweep (`sweep.py`, `--rounds 8`).
  - For each concurrency $C_k$, take the time window $[t_a,t_b]$: $t_a$ is the send time of the first steady request, and $t_b$ is the send time of the first drain request. All workers are busy during this period.
  - $X_k$ = the number of successful requests whose completion time (`start_ts + e2e_s`) falls inside this time window, divided by $t_b-t_a$.
  - $\hat\nu=\max_k X_k$. If $X$ at the largest concurrency is more than 5% higher than at the previous grid point, the replica is not yet saturated, and the concurrency grid must be extended upward to vLLM's `max_num_seqs`.
- **$\hat\mu_{g,c}$**: open-loop Poisson (`loadgen.py`), 300 seconds per rate.
  - SLO attainment rate = the fraction of requests with TTFT $\le T_{\text{TTFT}}$ and TPOT $\le T_{\text{TPOT}}$.
  - On a geometric rate grid with ratio 1.1, take the largest rate whose attainment rate is still $\ge\alpha$.
  - Then set $\hat\mu\leftarrow\min(\hat\mu,\hat\nu)$.
  - $T_{\text{TTFT}}$, $T_{\text{TPOT}}$, $\alpha$ must be fixed by the team before any $\mu$ run.
- **Maximum stable arrival rate** (cluster or single GPU, for P4 and P8):
  - Run open-loop at rate $\lambda$ for 600 seconds. Backlog $B(t)$ = sent − completed.
  - If the least-squares slope of $B(t)$ over the second half is $<0.01\lambda$, the run is judged stable.
  - On a geometric grid with ratio 1.1, take the largest stable rate.
  - **Do not use the completion rate under overload**: under overload, the completion rate of round-robin approaches $\Lambda_{\text{pool}}$ rather than $\Lambda_{\text{RR}}$, because the slow replicas, although building a backlog, still work at full speed.
- **Saturated completion rate of a single replica or a single slice** (for P3 and P6):
  - Send open-loop at 2 times the estimated capacity for 300 seconds, and take the number of requests completed in seconds 60–240 / 180.
  - Also record the actual class mix of the completions $\hat q$ during this period.
- **Implementation**: all of the above and the decisions in Sections 5 and 7.3 are in `analysis/estimate.py`. Details not specified here (time-window boundaries, how failed requests are counted, how the "maximum rate" is taken, how P2's lengths map to the grid, validity conditions for open-loop results, etc.) are fixed in D1–D13 at the top of that file, which were written on 2026-11-23 before any measurement data appeared and are not changed afterward.

## 5. Predictions and Checks (written down before seeing data)

### P1: The KV knee can be computed in advance

> **Outcome (2026-11-24/25)**: 5060 passed; 4090 failed (9 misjudged points). `docs/research_log.md` 2026-11-24 / 11-25.

**Prediction**: for each GPU type and each sweep point (in, out, c) with $c\le$ `max_num_seqs`:
- Predicted saturation: $S_{\text{pred}}=[\,c\lceil(\text{in}+\text{out})/\text{bs}\rceil>\text{num\_gpu\_blocks}\,]$.
- Observed saturation: $S_{\text{obs}}=[\,\text{preemptions}>0\ \lor\ \text{running\_max}<c\,]$, with values taken from `_points.csv`.
  - The second term covers the case where, when KV is insufficient, requests queue directly at admission without any preemption (review G10).

**Pass condition**: the accuracy for each GPU type is $\ge90\%$, and every mispredicted point is within one adjacent concurrency grid step of the predicted boundary.

**Non-triviality**: use the length-agnostic threshold $[\,c\ge c_0\,]$ as a control, with $c_0$ set to its best value on the same data. If the control also reaches $\ge90\%$, P1 is judged unable to discriminate.

### P2: Comparative advantage increases with input length

> **Outcome (2026-11-25)**: failed. r per input interval 3.91, 3.88, 3.51, 3.80, 3.77, not monotone (`results/profiling/20261125t120618z-sweep-rtx4090/p2.txt`).

**Prediction**:
- Use the merged capacity of Corollary 1 ($\kappa=\hat\nu$). The output fractions $q_{o|i}$ are taken from the output distribution within each input interval of the Azure conv trace, with output lengths mapped to the nearest sweep grid point (64 / 256 / 1024).
- $r_i = \hat\nu_{4090,i}/\hat\nu_{5060,i}$ satisfies:
  - for all adjacent $i$, $r_{i+1}\ge0.95\,r_i$ (5% allowance for measurement noise); and
  - $r_{\text{longest}}/r_{\text{shortest}}\ge1.2$.

**Control**: "both GPU types slow down by the same proportion" ($r$ constant), which does not satisfy the second condition.

**Consequences**:
- If it passes, split by an input threshold per Corollary 1.
- Whether or not it passes, report the gap between the LP optimum and the best threshold rule (descriptive result).

### P3: Mixed load follows time sharing (A1a, A1b)

**Method**:
- For each GPU type, measure the saturated completion rate $\hat\nu_{\text{mix}}$ under a 50/50 open-loop mixed load. The two classes are prefill-heavy (3072, 64) and decode-heavy (128, 1024).
- Each request **draws its class independently**. "Half of the workers send one class" cannot be used; that would yield the arithmetic mean (review G8).

**Prediction**: $\hat\nu_{\text{mix}}/\nu_{\text{lin}}\in[0.85, 1.15]$, where $\nu_{\text{lin}}=1/\sum_c\hat q_c/\hat\nu_c$, computed with the **actual class mix of completions** $\hat q$.

**Consequences**:
- $>1.15$: complementarity, violating A1a; Lemmas 1, 1b, 4 are no longer upper bounds, and the measured mixed capacity must be used instead.
- $<0.85$: violates A1b; the "achievable" statements do not hold.

**Non-triviality**:
- Prefill–decode complementarity under continuous batching is a mechanism that actually exists, so $>1.15$ is a possible outcome.
- If $\hat\nu_1/\hat\nu_2\ge3.09$, this interval also rules out "arithmetic mean" behavior (the discrimination threshold computed by the review).

### C1 (check before using $\Lambda_{\text{static}}$, not a prediction)

- For each GPU type, run a two-class mix at $\sum_c\lambda_c/\hat\mu_c=0.9$ for 600 seconds.
- Use $\Lambda_{\text{static}}$ only if every class has an attainment rate $\ge\alpha-0.05$; otherwise only report "A1-SLO does not hold" and do not use it in the conclusions.

### P4: Stability threshold of even split

**Prediction**: in the cluster experiment, the maximum stable arrival rate of round-robin (as defined in Section 4) falls within ±15% of $\Lambda_{\text{RR}}(\hat\nu)$.

**Control**: $\Lambda_{\text{pool}}(\hat\nu)$, i.e., perfect rate-weighted balancing.

**Non-triviality**: the two ±15% intervals do not overlap only when $\Lambda_{\text{pool}}/\Lambda_{\text{RR}}\ge1.353$. Compute this before running; if it falls short of this value, P4 is judged unable to discriminate.

### P4b: P2C is close to its upper bound

**Prediction**: the maximum stable arrival rate of the Ray Serve default router (P2C) falls in $[0.85,1.05]\times\Lambda_{\text{P2C}}(\hat\nu)$.
- $\Lambda_{\text{P2C}}=\min_B\text{pool}(B)/q_B\le\Lambda_{\text{pool}}$ is the upper bound of Lemma R4 in `docs/router.md` (`upper_bound.p2c_bound`).

**Rationale**:
- Lemma R4 gives the upper bound.
- P2C chooses a replica by queue length; fast replicas drain their queues quickly and receive more requests, so within the constraint of two candidates it should be close to the upper bound. In the simulated toy examples, the upper bound is tight.

**Why it may fail**: queue length counts requests, not work; Ray's caching makes the information stale (`docs/router.md` Section 4).

**Correction (2026-11-24, before data appeared)**: the original interval was $[0.85,1.05]\times\Lambda_{\text{pool}}$. The router review proved that P2C is limited by "picking only 2 out of 15": when the 4090 is more than 3.49 times faster than the 5060, the upper bound is already $<0.85\,\Lambda_{\text{pool}}$ and the original prediction could not possibly pass, so it was changed to use $\Lambda_{\text{P2C}}$ as the reference.

## 6. Implications for the Proposal

1. **The "ideal upper bound" becomes three reference rates** (weighted round-robin reaches $\Lambda_{\text{pool}}$ without looking at classes, see Lemma R0 in `docs/router.md`; the router comparison must include it): $\Lambda_{\text{RR}}\le\Lambda_{\text{pool}}\le\Lambda_{\text{thr}}$. Comparing routers then means seeing where each router falls. $\Lambda_{\text{static}}$ serves as a reference only after passing C1.
2. **"How many 5060s is 1 4090 worth" is answered per class**: for each class it is $r_c$; the conversion for the whole cluster is given by $\Lambda_{\text{pool}}$ and $\Lambda_{\text{thr}}$.
3. **A split based only on input length must use merged classes** (Corollary 1).
4. **The tools already exist**: the open-loop load generator (`profiling/loadgen.py`) is already written. Measuring cluster-level round-robin and the maximum stable rate requires `loadgen.py` to support multiple endpoints, or using the Ray Serve router.
5. **SLO thresholds must be fixed first**: $T_{\text{TTFT}}$, $T_{\text{TPOT}}$, $\alpha$ must be fixed before measuring $\mu$; attainment is computed per class, and requests are not dropped.

## 7. HAMi Slicing (GPU slicing)

### 7.1 Setup

One 4090 is sliced into $K$ parts with HAMi (`nvidia.com/gpumem-percentage` = $\lfloor100/K\rfloor$), and each part runs one vLLM, i.e., one Ray worker (`gpu-4090-slice` in `k8s/kuberay/raycluster.yaml`; profiling uses `scripts/render_slices.sh`).
- With $K=3$, each part is about 8106 MiB, close to the 5060's 8151 MiB, so "a 4090 sliced into 3 parts" can be compared directly with a physical 5060: the same memory, but shared compute.

There are two compute modes:

- **free** (`gpucores: 0`): compute is not limited. The kernels of the $K$ processes are executed by the driver in turn, and kernels from different processes do not run concurrently (HAMi-core does not use MPS).
- **capped** (`gpucores:` $\lfloor100/K\rfloor$): HAMi-core throttles with tokens, using feedback from the utilization reported by NVML (HAMi-core README: "SM utilization is limited with a self-implemented time-sharing scheme").
  - Under the default policy, the limit takes effect when it is 1–99: `utilization_switch` in `src/multiprocess/multiprocess_memory_limit.c` defaults to 1. (In practice it had no measurable effect on vLLM: P7 and E1, 2026-12-14.)
  - This was obtained by reading HAMi-core master (2026-11-21, `4314e0a`); the version shipped with HAMi 2.9 on the cluster may differ.

In either mode, HAMi **neither partitions SMs nor isolates memory bandwidth**; it only limits memory **capacity**.

### 7.2 Theory

Slicing violates A2: the $K$ replicas on the same GPU are not independent. So an additional assumption is introduced:

- **A4 (slicing does not beat the whole GPU)**: for a 4090 sliced into $K$ parts, the per-class completion counts $n_c$ summed over all slices satisfy $\sum_c n_c/\nu^{\text{whole}}_c\le T(1+o(1))$ over any interval of length $T$.
  - **Why it may fail**: vLLM with a small model has non-negligible CPU overhead at every step (scheduling, sampling). While one slice is doing CPU work, the GPU can run another slice's kernels in the meantime. P6 tests this directly.

**Lemma 4 (slicing does not raise the "GPU-type-aware" and "class-agnostic" upper bounds)**

Under A1a (for the 5060 and the whole 4090), A4, A5, regardless of which 4090s are sliced:
- any stable router is $\le\Lambda_{\text{thr}}(\nu^{\text{whole}})$;
- any class-agnostic stable router is $\le\Lambda_{\text{pool}}(\nu^{\text{whole}})$.

Both are the values of the unsliced cluster.

*Proof*: combine all slices of each sliced GPU and treat them as one 4090 replica. The constraint given by A4 is the same as the constraint A1a gives for one whole replica, so the arguments of Lemmas 1 and 1b are unchanged. ∎

**Lemma 5 (stability threshold of even split on a sliced cluster)**

- Cluster $12\times$5060 + $3K\times$slice:
  $$\Lambda^{(K)}_{\text{RR}}=(12+3K)/\max(L_{5060},L^{(K)}_{\text{slice}})$$
  where $L^{(K)}_{\text{slice}}$ is computed with $\nu^{(K)}$, i.e., the saturated throughput of each slice **while the other $K-1$ slices are fully loaded at the same time**.
  - Even split puts load on all slices at the same time, so $\nu^{(K)}$ corresponds exactly to the actual operating point.
- Without slicing: $\Lambda_{\text{RR}}=15/\max(L_{5060},L_{4090})$.

*Proof*: apply Lemma 3 directly. ∎

**Implications**:
- Slicing **cannot** raise the limit of any router that "balances load" (Lemma 4), including the Ray Serve default P2C. Its costs are KV capacity (P5), throughput (P6), and isolation (P7).
- But it can help **even-split** routers: slicing the 4090 into slices about the size of a 5060 keeps even split from being held back by the difference between the big and small GPUs. The gain is
  $$G=\Lambda^{(3)}_{\text{RR}}/\Lambda_{\text{RR}}$$
  and is generally computed from the measured $\nu$. If the 4090 is faster than the 5060 ($L_{4090}\le L_{5060}$) and a slice is no slower than a 5060 ($L^{(3)}_{\text{slice}}\le L_{5060}$), then $G=21/15=1.4$.
- So "using GPU virtualization instead of making the router heterogeneity-aware" is useful only when the router **does not balance load**. For dynamic routers such as P2C, the value of slicing should be judged by latency or isolation (P7, descriptive results), not by capacity.

### 7.3 Predictions (written down before seeing data)

**P5: The KV wasted by slicing can be computed in advance**

> **Outcome (2026-11-24)**: failed, the formula missed by +10.05% (threshold ±10%); measured value used.

- **Prediction**: let $W$ be the weight size and $b$ the KV bytes per token, and infer $O$ from the whole-GPU measurement: $O = 0.85\,M - W - K_{\text{whole}}\cdot b$. Then the total KV capacity of the $K$ slices is approximately
  $$K_{\text{whole}} - (K-1)(W+O)/b$$
- **Pass condition**: the measured value is within ±10% of the predicted value.
- **Control**: "proportional split", total $= K_{\text{whole}}$. P5 has discriminating power only when the two differ by $>20\%$.
  - Estimated with Qwen2.5-1.5B, $K=3$, $O\approx1$ GiB, the difference is about 290k tokens, about 47% of $K_{\text{whole}}$.
- **Dependency**: HAMi must make the total memory that vLLM sees equal the slice size. If vLLM sees the whole GPU, P5 will fail clearly, and this itself must also be recorded.

**P6: The throughput loss from slicing is larger for decode-heavy than for prefill-heavy requests**

> **Outcome (2026-12-14)**: passed: decode-heavy 0.778, prefill-heavy 0.929.

- **Measurement**: $\nu^{(K)}_{\text{sum}}$ = the sum of the saturated completion rates (Section 4) of the slices while all $K$ slices are fully loaded at the same time. Each slice has its own `loadgen.py`, and they start at the same time.
- **Prediction** (free mode, $K=3$):
  - decode-heavy (128, 1024): $\nu^{(3)}_{\text{sum}}/\nu^{\text{whole}}\le0.8$;
  - prefill-heavy (3072, 64): the ratio is at least 0.1 higher than for decode-heavy.
- **Rationale**:
  - Each decode step reads the weights once. After slicing, each slice's batch is only about 1/3, yet each slice reads its own copy of the weights, and the kernels cannot run concurrently.
  - A rough estimate of the ratio is $\approx(W+Bb_{\text{ctx}})/(KW+Bb_{\text{ctx}})$, about 0.56 under the estimates above.
  - Prefill processes thousands of tokens at once, so the weight reads are amortized.
- **Control**: "slicing has no cost", ratio ≈ 1.
- **A ratio $>1.05$ for any class** means A4 does not hold, and then Lemma 4 does not hold either.

**P7: Isolation**

> **Outcome (2026-12-14)**: failed: free 4.04×, capped 4.03×; `gpucores` had no measurable effect, also without CUDA graphs (E1). `docs/research_log.md` 2026-12-14.

- **Measurement**: the victim slice runs `sweep.py` with (128, 512), c=1; the other $K-1$ slices are fully loaded with `loadgen.py`. Compare the victim's TPOT p50 (with neighbors / without neighbors).
- **Prediction**:
  - free mode: ratio $\ge1.5$;
  - capped mode: ratio $\le1.2$, but the TPOT "without neighbors" is higher than in free mode (it is throttled).
- **Control**: "HAMi slices are isolated from each other", ratio ≈ 1 in both modes.
- Physical 5060s are on different nodes and do not affect each other in the first place, so they do not need to be measured.

**P8: Effect of slicing on even split and P2C**

- **P8a**: the ratio of the maximum stable arrival rates of round-robin (sliced cluster / whole-GPU cluster) falls within ±15% of $G$.
  - $G$ is computed from the measured $\nu$ before running. When $1/1.353<G<1.353$, the interval overlaps with the ±15% interval of the control "no effect" (ratio 1), and P8a is judged unable to discriminate.
  - (Correction 2026-11-23, before data appeared: originally only $G<1.353$ was written, which missed the side where $G$ is very small. When a slice is much slower than a 5060, $G$ may be below 1.)
- **P8b**: the ratio of the maximum stable arrival rates of P2C (sliced / whole) is $\le1.05$.
  - This is a direct corollary of Lemma 4. Exceeding it means that A4 does not hold, or that P2C without slicing is far from $\Lambda_{\text{pool}}$.

## References

- G. B. Dantzig, "Discrete-Variable Extremum Problems," *Operations Research* 5(2):266–288, 1957. doi:10.1287/opre.5.2.266 (greedy solution of the fractional knapsack).
- Demystifying Cost-Efficiency in LLM Serving over Heterogeneous GPUs, arXiv 2502.00722 (ICML 2025).
- HAMi v2.9.0: `docs/config.md` (resource names, default behavior of `gpucores`), `pkg/device/nvidia/device.go:465-469` (how `use-gputype` is matched).
- HAMi-core (`4314e0a`): README, `src/multiprocess/multiprocess_memory_limit.c`, `src/multiprocess/multiprocess_utilization_watcher.c`.
