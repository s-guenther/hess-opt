#!/usr/bin/env python3
import numpy as np


class TimeSeries():
    def __init__(self, t, x=None, dt=None):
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
