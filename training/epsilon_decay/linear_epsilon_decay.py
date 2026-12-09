class LinearEpsilonDecay:
    def __init__(
        self, 
        eps_start: float,
        eps_end: float,
        eps_decay_rate: int
    ) -> None:
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_rate = eps_decay_rate

    def update_eps(self, ep: int) -> float:
        """
        Returns the updated value of epsilon in a linear way

        Parameters
        ----------
        ep: int 
            The episode number 

        Returns 
        -------
        eps: float 
            Epsilon
        """
        return self.eps_end + (self.eps_start - self.eps_end) * max((1 - ep / self.eps_decay_rate), 0)
        
