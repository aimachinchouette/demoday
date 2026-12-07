from abc import ABC, abstractmethod
from pathlib import Path


class BaseModel(ABC):
    """Contrat que chaque modèle de classification CEFR doit respecter."""

    @abstractmethod
    def fit(self, texts: list[str], labels: list[str]) -> None:
        """
        Entraîne le modèle.
        Apprend à associer les textes à leurs niveaux CEFR.

        texts contient les textes d'entraînement.
        labels contient leur niveau CEFR, dans le même ordre :
        labels[i] est le niveau du texte texts[i].
        """
        raise NotImplementedError

    @abstractmethod
    def predict(self, texts: list[str]) -> list[str]:
        """
        Prédit un niveau CEFR pour chaque texte.

        La liste renvoyée a le même ordre et la même longueur que texts.
        Chaque élément est un niveau, par exemple "A1", "B2" ou "C1".
        """
        raise NotImplementedError

    @abstractmethod
    def save(self, output_dir: Path) -> None:
        """Sauvegarde le modèle entraîné dans le répertoire indiqué."""
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def load(cls, model_dir: Path) -> "BaseModel":
        """Recharge un modèle sauvegardé dans le répertoire indiqué."""
        raise NotImplementedError

    @abstractmethod
    def predict_proba(self, texts: list[str]) -> list[list[float]]:
        """
        Retourne les probabilités des niveaux CEFR pour chaque texte.

        Pour chaque texte, la liste contient six valeurs dans cet ordre :
        A1, A2, B1, B2, C1, C2. Leur somme doit être égale à 1.
        """
        raise NotImplementedError
