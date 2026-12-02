from trainers.experience_replay.experience import Experience
from random import choices

class ExperienceBuffer:
    def __init__(self, max_size: int):
        self.buffer = []
        self.max_size = max_size
        self.nbr_experience = 0

    def get_mini_batch(self, nbr: int) -> list[Experience]:
        """
        Gives a mini batch of pasts experiences used for the experience replay.

        Parameters
        ----------
        nbr : int
            The number of experiences in the mini batch

        Returns
        -------
        mini-batch : list
            Random list of nbr experiences
        """
        return choices(self.buffer, k=nbr)

    def put_experience(self, experience: Experience):
        """
        Put an experience in the buffer and remove one experience if the buffer has reach his maximum size.
        Parameters
        ----------
        experience : Experience
            The experience put in the buffer

        Returns
        -------
        """
        if self.nbr_experience >= self.max_size:
            self.buffer.pop(0)
        else:
            self.nbr_experience += 1
        self.buffer.append(experience)

