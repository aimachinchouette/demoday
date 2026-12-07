# frontend

## stack technique (à revoir)
| Technologie | Motivation | Usage dans le projet |
|---|---|---|
| TypeScript (strict) | Sécurité de typage, partage avec le mobile | Tous les packages |
| pnpm workspaces | Monorepo léger pour mutualiser le code | `api-client`, `core`, `web` (et mobile plus tard) |
| React 18 | Partage possible avec React Native | UI web |
| Vite | Démarrage et rebuild rapides, proxy de dev | Build et serveur de dev, proxy vers l'API |
| React Router | Routage standard, routes protégées | Pages, gardes `RequireAuth` / `RequireAdmin` |
| TanStack Query | Cache serveur, pagination infinie, invalidation | Hooks de données (flux, articles, admin) |
| Tailwind CSS 4 | Mise en page rapide, thème clair/sombre | Styles de l'application |
| DOMPurify | Défense en profondeur contre le XSS | Nettoyage du HTML des articles à l'affichage |
| `@rss/api-client` (maison) | Un seul client typé pour web et mobile | Appels API, refresh automatique du token sur 401 |
| `@rss/core` (maison) | Logique sans UI, réutilisable en React Native | Authentification, hooks, validation des formulaires |
| openapi-typescript | Garder le client aligné sur le backend | Génération des types depuis `/api/openapi.json` (`pnpm gen:api`) |
| nginx | Même origine pour front et API, pas de CORS | Service des fichiers statiques et reverse proxy en production |
