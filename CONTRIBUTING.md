# Guia de Contribuição e Padrões de Commit

Este projeto adota a convenção Conventional Commits para padronização do histórico de versões.

---

## 1. Estrutura Obrigatória

As mensagens de commit devem seguir o formato:

```text
<tipo>(<escopo-opcional>): <descrição>
```

O repositório possui validação ativa via Git hook (`.githooks/commit-msg`). Mensagens fora do padrão são rejeitadas.

---

## 2. Tipos Permitidos

| Tipo | Descrição | Exemplo |
| :--- | :--- | :--- |
| `feat` | Nova funcionalidade ou componente | `feat(sensor): add 2d lidar raycaster to jackal` |
| `fix` | Correção de erro ou falha | `fix(ros2): resolve timestamp sync in rviz relay` |
| `docs` | Alterações em documentação ou comentários | `docs(readme): update execution instructions` |
| `refactor` | Refatoração interna sem alteração de comportamento | `refactor(mdp): simplify quat inverse transformation` |
| `test` | Adição ou alteração de testes | `test(actions): add unit tests for skid steer kinematics` |
| `chore` | Manutenção de dependências, scripts ou configurações | `chore(git): configure commit validator hook` |
| `perf` | Otimização de desempenho ou tensores GPU | `perf(env): enable cuda graphs in newton solver` |
| `ci` | Alterações em automações ou pipelines | `ci(workflow): add automated lint and format check` |
| `build` | Empacotamento, dependências e uv | `build(deps): update rsl-rl-lib dependency` |

---

## 3. Diretrizes de Mensagem

* Escreva a descrição em tom imperativo e direto (exemplo: `add lidar` em vez de `added lidar`).
* Não adicione ponto final na primeira linha do commit.
* Especifique o escopo sempre que a alteração for pontual (exemplo: `(jackal)`, `(ros2)`, `(mdp)`, `(docs)`).

---

## 4. Ativação do Hook Local

Para configurar o validador de mensagens localmente:

```bash
git config core.hooksPath .githooks
```
