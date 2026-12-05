"""Evaluate accuracy and fairness metrics for a run."""

# optional code for loading the cache (task 38) -- feel free to rewrite
from fairkg.eval.eval_cache import load_eval_cache
cache = load_eval_cache("data/cache/eval_p166_v1_seed42", split_dir="data/splits/p166_v1_seed42")
test = cache.queries["test"]
r, c = test.batch_filter(start, stop)   # for one batch of queries
scores[r, c] = float("-inf")            # other true awards can never beat the target
groups = cache.query_frame("test")      # gender / region / degree_bucket per query
