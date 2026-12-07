# frontend

## stack technique
| Technologie | Motivation | Usage dans le projet |
|---|---|---|
| React | Bibliothèque d'interface courante, partage possible avec React Native | Toute l'interface, dans `frontend/src/main.jsx` |
| Vite | Démarrage et rebuild rapides | Serveur de dev (`npm run dev`) et build (`npm run build`) |
| npm | Gestionnaire de paquets fourni avec Node.js | Installation des dépendances (`npm install`) |
| lucide-react | Jeu d'icônes léger | Icônes de l'interface |
| DOMPurify | Défense contre le XSS | Nettoyage du HTML des articles à l'affichage |
| CSS (`style.css`) | Pas de dépendance supplémentaire | Styles et thèmes de l'application |
| Web Speech API (navigateur) | Lecture audio sans service externe | Écoute des articles |

Le port d'écoute se règle avec `VITE_PORT` et l'adresse de l'API avec `VITE_API_URL`, dans `frontend/.env`.

## fonctionnalités
- connexion avec un compte (e-mail et mot de passe)
- abonnement à des flux RSS, renommage et désabonnement
- liste des articles avec leur niveau CEFR, recherche, filtre par niveau (jusqu'au niveau choisi ou niveau exact)
- lecture d'un article et lien vers la source
- écoute d'un article : voix américaine ou britannique, trois vitesses
- favoris et suivi des articles lus
- affichage en cartes ou en liste
- trois thèmes : clair, sombre, contraste élevé
