from abc import ABC, abstractmethod
#abc: abstract base class ,used to create abstract classes in python
#abstract method: a decorator that forces child classes to implement specific methods
import numpy as np   # to represent embdding vectors

class BaseEmbedder(ABC):   #abc makes basemebedder an abstract class
    """
    common interface for embedding models
    """

    @property       #makes it a property
    @abstractmethod
    def dimension(self) -> int :     #This property returns the number of numerical values in an embedding vector.
        """
        return the embedding vector dimension
        """

        pass

    @property    #It allows us to access a method like an attribute.
    @abstractmethod    #It forces every concrete child class to provide its own implementation.
    def model_name(self) -> str:
        """return the embedding model name"""

        pass

    @abstractmethod
    def embed_query(self,query:str) -> np.ndarray:
        """
        generate an ambedding for a text query
        """

        pass   #placeholder that performs no operation.