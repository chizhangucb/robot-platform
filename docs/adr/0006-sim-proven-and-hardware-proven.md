# Two labels for done: sim-proven and hardware-proven

The build's bar for done is sim-proven: every feature works end to end on simulated stations, offline. Each feature also carries a second label, hardware-proven, which starts at zero and flips only after a bench session on a real station. We keep them apart because real-arm proof depends on bench time and trial counts that more agents cannot compress, and calling a feature done on simulation alone would hide that.
