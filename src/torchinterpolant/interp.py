import torch


class TorchInterpolant(torch.nn.Module):
    """Interpolator object that provides N-dimensional interpolation between monotonically
    increasing sample points, with extrapolation beyond sample points.

    Args:
        xp: The :math:`x`-coordinates of the data points, must be increasing and 1d
        fp: The :math:`y`-coordinates of the data points; the "dim" dimension must match the size of xp.
        dim: The dimension of y to interpolate; default is 0, so that the *first* dimension of y must match the size of xp.
        method: How to interpolate between points. Options are:
            - 'linear': Extrapolate linearly beyond range of xp values.
            - 'nearest': Uses the nearest existing value. Nearest forces `extrapolate` to behave as 'constant' (for obvious reasons). If multiple values are nearest, will return the first one
        extrapolate: How to handle values outside the range of `xp`. Options are:
            - 'linear': Extrapolate linearly beyond range of xp values.
            - 'constant': Use the boundary value of `fp` for `x` values outside `xp`.
    """

    def __init__(
        self,
        xp: torch.Tensor,
        fp: torch.Tensor,
        dim=0,
        method: str = "linear",
        extrapolate: str = "linear",
    ):
        super().__init__()
        self.dim = dim
        self.register_buffer("xp",xp.squeeze())
        if self.xp.ndim != 1:
            raise ValueError("Expected an xp tensor that can be squeezed to 1D")
        if torch.any(self.xp.diff() <= 0):
            raise ValueError("Expected a monotonically increasing xp tensor")
        self.register_buffer("fp",fp.movedim(self.dim, 0))
        if self.fp.shape[0] != self.xp.shape[0]:
            raise ValueError(
                "fp size incompatible with xp size; fp[dim] and xp must match"
            )
        self.method = method
        if method == "nearest":
            self.extrapolate = "constant"
        else:
            self.extrapolate = extrapolate

        if self.method == "linear":
            # slopetensor's last dimension should be the length of xp minus 1, and its other dimensions should be the size of the data dimensions of fp
            # offsetTensor's last dimension should be the length of xp minus 1, and its other dimensions should be the size of the data dimensions of fp
            # tensors of slopes and offsets st s_t[i]*x+o_t[i] = f for xp[i] <= x <= xp[i+1]
            math_xp = self.xp.reshape((-1,) + (1,) * (self.fp.ndim - 1))
            slope_tensor = torch.diff(self.fp, dim=0) / torch.diff(math_xp, dim=0)
            offset_tensor = self.fp[:-1] - slope_tensor * math_xp[:-1]
            self.register_buffer("param_tensor",torch.stack((slope_tensor, offset_tensor), dim=1))
            self.linear_index_lim = self.param_tensor.shape[0] - 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns the one-dimensional piecewise linear interpolant evaluated at :math:`x`.

        Args:
            x: The :math:`x`-coordinates at which to evaluate the interpolated
                values.

        Returns:
            The interpolated values, same size as `x`.
        """
        singleInference = x.ndim == 0
        x = torch.atleast_1d(x.squeeze())
        if x.ndim != 1:
            raise ValueError("Expected a tensor that can be squeezed to 1D")

        if self.method == "linear":
            # clamp the input to the extremes of the data set in order to do constant extrapolation
            if self.extrapolate == "constant":
                x = x.clamp(min=self.xp[0], max=self.xp[-1])

            # tensor of indices i such that xp[i-i] < x <= xp[i], minus 1
            # note that as above, s_t[i]*x+o_t[i] = f for xp[i] <= x <= xp[i+1]
            # so if xp = [0,1,2], x = 0.5, indices = [0], s_t[0]*x + o_t[0]
            indices = torch.searchsorted(self.xp, x, right=False) - 1
            indices = indices.clamp(min=0, max=self.linear_index_lim)
            params = self.param_tensor.index_select(0,indices)
            exp_x = x.reshape((-1,) + (1,) * (self.fp.ndim - 1))
            result = params[:, 0] * exp_x + params[:, 1]
        else:
            hi = torch.searchsorted(self.xp, x)
            lo = (hi - 1).clamp(min=0)
            hi = hi.clamp(max=self.xp.numel() - 1)
            use_lo = (x - self.xp[lo]) <= (self.xp[hi] - x)           # <= keeps first-wins on ties
            idx = torch.where(use_lo, lo, hi)
            result = self.fp.index_select(0, idx)   

        if singleInference:
            return result.squeeze(dim=0)
        return result.movedim(0, self.dim)
