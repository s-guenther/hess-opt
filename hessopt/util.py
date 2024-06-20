#!/usr/bin/env python3
"""
This module provides utility functions and classes for handling time series
data.

The main class included in this module is:

    TimeSeries
        A class to represent and manage time series data with attributes for 
        time (`t`), values (`x`), and time steps (`dt`). The class can handle 
        different initialization scenarios to accommodate various input
        formats.
"""

import numpy as np


class TimeSeries():
    def __init__(self, t, x=None, dt=None):
        """
        Initialize a TimeSeries object.

        This class represents a time series with time (`t`), value (`x`), 
        and time step (`dt`) attributes. The initialization can handle 
        different cases based on the provided arguments.

        Parameters
        ----------
        t : array-like or TimeSeries
            If `x` and `dt` are not provided, `t` is interpreted as the 
            value array (`x`). If `dt` is provided, `t` is interpreted as the 
            value array (`x`). If `t` is a TimeSeries object, its attributes 
            are copied to the new instance.
        x : array-like, optional
            Value array corresponding to the time array `t` (default is None).
        dt : float or array-like, optional
            Time step array or scalar value. If not provided and `x` is None, 
            `dt` is assumed to be ones (default is None).

        Notes
        -----
        - If only `t` is provided, it is interpreted as the value array (`x`), 
          and `t` is set to a range from 1 to the length of `x`.
        - If `t` and `dt` are provided but not `x`, `t` is interpreted as the 
          value array (`x`), and `dt` is used as the time step for each value.
        - If `t` is a TimeSeries object, its attributes are copied to the new 
          instance.
        """
        # Special Case 1: argument is already a time series
        if isinstance(t, TimeSeries):
            self.x = t.x
            self.t = t.t
            self.dt = t.dt
            return

        # Special case 2: only t provided, which is interpreted as the x values
        # without a time vector
        if x is None and dt is None:
            self.x = np.array(t)
            self.t = np.arange(len(t)) + 1
            self.dt = np.ones(len(t))
            return

        # Special case 3: t and dt provided, but not x - t is interpreted as
        # the x values dt is expected to be a scalar and used for every time
        # step 
        if x is None and dt is not None:
            self.x = np.array(t)
            self.dt = np.ones(len(t))*dt
            self.t = np.cumsum(self.dt)
            return
        
        self.t = np.array(t)
        self.x = np.array(x)
        self.dt = np.diff(np.concat([0], t))
    
    def __len__(self):
        return len(self.x)
