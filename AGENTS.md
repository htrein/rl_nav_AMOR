# Regras e Diretrizes do Projeto AMOR-Nav

## 1. Git e Controle de Versão
- **NUNCA executar `git push` sem a autorização explícita do usuário.**
- O agente pode criar commits locais (`git commit`) quando solicitado ou necessário, mas o envio para o repositório remoto (`git push origin <branch>`) deve sempre aguardar confirmação prévia e explícita do usuário.

## 2. Padrão Obrigatório de Mensagens de Commit (Conventional Commits)
- Todo commit DEVE seguir estritamente o padrão Conventional Commits: `<tipo>(<escopo-opcional>): <descrição>`.
- O repositório possui um Git Hook ativo em `.githooks/commit-msg` que rejeita commits fora do padrão.
- Tipos permitidos:
  - `feat`: Novas funcionalidades
  - `fix`: Correção de bugs
  - `docs`: Documentação e guias
  - `refactor`: Refatoração interna
  - `test`: Testes unitários/integração
  - `chore`: Manutenção, scripts, hooks, dependências
  - `perf`: Otimização de desempenho
  - `ci`: Integração contínua
  - `build`: Sistema de empacotamento / uv
