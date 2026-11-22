# GeM

Use `mode: signed` for signed features. The default `mode: clamp` remains the
original GeM baseline. Both produce one descriptor value per input channel
and learn a single global exponent, initialized to 3.

For each channel, signed GeM pools the positive magnitudes and negative
magnitudes independently and subtracts the two pooled values. Both means use
**all** spatial positions, including zeros on the inactive side. For
$x_+=\max(x,0)$ and $x_-=\max(-x,0)$, the operator away from its numerical
continuation at zero is

$$
g = \left(\operatorname{mean}(x_+^p)\right)^{1/p}
  - \left(\operatorname{mean}(x_-^p)\right)^{1/p}.
$$

Configure the operator as `{type: GeM, mode: signed}`. Both modes return
`(descriptor [B,C], {"p": exponent [1,1,1]})` for input `[B,C,H,W]`.

Older `GeM(mode="abs")` configurations require the original implementation to
reproduce magnitude pooling. Switching to `signed` changes the descriptor
even when the checkpoint's learned exponent loads successfully. Recompute
features and rebuild indexes after changing the pooling operator.
