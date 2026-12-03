# Method selection

Sella and BA-Sella use the same local, single-ended saddle optimizer.
The scientific distinction is whether known bond changes provide a more
reliable definition of the intended unstable mode than the supplied initial
mode alone.

Sella allows the lowest-curvature mode to evolve from the supplied
`MODECAR` and the optimizer's approximate Hessian. BA-Sella additionally biases
that Hessian toward a collective direction constructed from expected
bond-forming and bond-breaking motions.

This reference includes some general guidance around when to use Sella vs BA-Sella.
However, be aware that theoretical guidance only goes so far -- sometimes either 
approach can do better, and you should feel free to experiment with both if needed.


## General guidance

Choose Sella when the intended mode is already well represented, the
reaction is dominated by collective motion, or bond identity/mapping is not
reliable. Sella is also the scientifically honest fallback when the
event cannot be represented as one reviewed bond-rearrangement vector.

BA-Sella can be a better choice if the expected transition mode is dominated
by specific, unambiguous bond formation / breaking, and there is a risk of 
Sella following an unrelated soft mode. It may also be a good choice when 
we tried Sella initially, but endpoint connectivity revealed that it converged 
to an unrelated soft mode.

You may optionally construct the candidate bond vector to use as a diagnostic, comparing 
it with the normalized, fixed-DOF-projected `MODECAR`:

- strong alignment supports Sella because the initial mode already
  represents the intended bond motion;
- weak alignment combined with high confidence in the bond vector supports
  BA-Sella; and
- weak alignment combined with uncertainty about the bond vector means the
  initial guess or reaction definition should be reconsidered rather than
  forcing BA-Sella.

This pre-run comparison is only a diagnostic. BA-Sella compares the bond vector
with Sella's evolving lowest Hessian mode during optimization, not permanently
with the initial `MODECAR`.
