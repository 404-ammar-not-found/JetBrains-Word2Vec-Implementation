# Word2Vec

This repository contains a compact implementation of the Word2Vec Skip-gram model (training, utilities, and a minimal dataset loader). The implementation and training loop are in the `src/` folder.

**Quick start**

- Train / run: `python src/main.py`

**What this implements**

- Skip-gram Word2Vec (predict context given center word)
- Efficient training via negative sampling

**Math (Skip-gram objective)**

Let $V$ be the vocabulary size. Each word w has two vector representations: the input (center) vector $v_w \in \mathbb{R}^d$ and the output (context) vector $u_w \in \mathbb{R}^d$.

Softmax probability of observing context word $w_O$ given center $w_I$:

$$
P(w_O \mid w_I) = \frac{\exp\big(u_{w_O}^T v_{w_I}\big)}{\sum_{w=1}^V \exp\big(u_w^T v_{w_I}\big)}
$$

The full softmax log-likelihood is expensive for large $V$. Negative sampling approximates the objective for a positive pair $(w_I,w_O)$ by contrasting it with $K$ negative samples $w_1,\dots,w_K$ drawn from a noise distribution:

$$
\mathcal{L}_{\text{NS}}(w_I,w_O) = -\Big[\log\sigma\big(u_{w_O}^T v_{w_I}\big) + \sum_{k=1}^K \log\sigma\big(-u_{w_k}^T v_{w_I}\big)\Big]
$$

where $\sigma(x)=1/(1+e^{-x})$ is the sigmoid.

Gradient terms (intuition):

- For the positive pair $(w_I,w_O)$ the model increases $u_{w_O}^T v_{w_I}$ by a factor proportional to $1-\sigma(u_{w_O}^T v_{w_I})$.
- Each negative sample $w_k$ pushes $u_{w_k}^T v_{w_I}$ down proportional to $\sigma(-u_{w_k}^T v_{w_I})$.

In vector form, the (stochastic) updates for center vector $v_{w_I}$ and an output vector $u_{w}$ follow gradients of $\mathcal{L}_{\text{NS}}$ and are implemented in `src/training.py`.

**Files**

- `src/main.py`: training entry point
- `src/training.py`: training loop, negative sampling, and updates
- `src/word2vec_model.py`: model parameter containers and forward computations
- `src/vocab.py`, `src/load_dataset.py`, `src/utility.py`: helpers and data handling

**References**

- For the math and intuition used here, see: Pournejatian — "The Math Behind Word2Vec (Skip-gram)". (Used as a reference for equations and negative sampling explanation.)
	https://pournejatian.medium.com/the-math-behind-word2vec-skip-gram-implementation-ab9995730b7e


