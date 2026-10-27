# Regras e Diretrizes do Projeto AMOR-Nav

## 1. Git e Controle de Versão
- **NUNCA executar `git commit` nem `git push` sem a autorização prévia e explícita do usuário.**
- O agente pode criar ou editar arquivos e executar testes locais quando solicitado, mas qualquer criação de commit local (`git commit`) ou envio para o repositório remoto (`git push`) é estritamente proibida sem uma solicitação ou confirmação direta e expressa do usuário.

## 2. Padrão Obrigatório de Mensagens de Commit (Conventional Commits)
- Quando autorizado a comitar, todo commit DEVE seguir estritamente o padrão Conventional Commits: `<tipo>(<escopo-opcional>): <descrição>`.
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

## 3. Embasamento em Fontes Oficiais e Documentação Obrigatória
- **Fundamentação Técnica**: Toda implementação significativa (arquitetura de rede, cinemática de atuadores, termos analíticos de recompensa, integração sensorial, modificações algorítmicas de RL ou pontes de comunicação) DEVE ter embasamento estrito em fontes oficiais reconhecidas:
  - Artigos científicos revisados por pares (ex: IEEE, Science Robotics, CoRL, SIGGRAPH).
  - Documentação e repositórios oficiais dos frameworks (NVIDIA Isaac Lab, Omniverse, ROS 2).
  - Manuais técnicos e especificações oficiais de fabricantes (Clearpath Robotics).
- **Rastreabilidade e Documentação**:
  - É expressamente proibido introduzir heurísticas arbitrárias, fórmulas ad-hoc ou decisões técnicas sem proveniência identificável.
  - Toda nova implementação ou decisão de projeto relevante DEVE ser explicitamente documentada nos arquivos correspondentes (`docs/ATRIBUICAO_E_ORIGEM.md`, `docs/TUTORIAL_ISAACLAB.md` e `README.md`), citando as referências de origem e diferenciando o que é da literatura do que é contribuição própria.

## 4. Princípios de Engenharia de Software

Estas diretrizes valem para qualquer tarefa de código. Se uma instrução específica do projeto conflitar com elas, a instrução do projeto vence.

### 1. Implementação mínima e completa
- Implemente o mínimo necessário para cumprir a tarefa por completo: nem menos (sem deixar partes quebradas ou pela metade), nem mais.
- Não adicione funcionalidades, parâmetros, opções, flags ou abstrações "para o futuro" que ninguém pediu (YAGNI).
- Evite código verboso: sem boilerplate desnecessário, wrappers triviais, camadas que só repassam chamadas, nem classes onde uma função resolve.
- Não escreva código dispensável: sem validações redundantes, tratamento de erros para cenários impossíveis, logs decorativos ou comentários que repetem o código.
- Antes de escrever uma função ou utilitário, verifique se já existe no projeto, na biblioteca padrão da linguagem ou em uma dependência já instalada, e reutilize.
- Prefira bibliotecas maduras e já usadas no projeto a reimplementar à mão (parsing, datas, HTTP, criptografia, validação, estruturas de dados, etc.).
- Só adicione uma dependência nova se ela simplificar claramente a solução; justifique e liste as alternativas, incluindo a biblioteca padrão.
- Entre duas soluções corretas, escolha a mais curta e simples de ler e manter.
- Ao final, revise o diff e remova tudo que não é indispensável para a tarefa.

### 2. Antes de escrever código
- Leia o código existente relacionado à tarefa antes de propor mudanças. Não assuma estrutura, nomes ou APIs: verifique.
- Se o pedido for ambíguo ou tiver mais de uma interpretação razoável, declare a suposição que está fazendo (ou pergunte, se o erro for caro).
- Para mudanças não triviais, apresente um plano curto (o que muda, onde e por quê) antes de implementar.
- Entenda a causa raiz de um bug antes de corrigi-lo. Não trate sintomas.

### 3. Escopo e disciplina de mudança
- Faça a menor mudança que resolve o problema. Não refatore, renomeie ou reformate código fora do escopo pedido.
- Se encontrar problemas não relacionados, mencione-os no final, mas não os corrija sem autorização.
- Mantenha cada mudança coesa: uma intenção por alteração, fácil de revisar e de reverter.

### 4. Qualidade de código e autenticidade (sem "cara de IA")
- Priorize clareza sobre esperteza. O código é lido muito mais vezes do que escrito.
- **Código natural e idiomático**: Os códigos devem ser bem escritos, concisos e diretos ao ponto, sem aspecto mecânico de código gerado por IA (evite abstrações artificiais, classes desnecessárias ou wrappers vazios).
- **Sem comentários com cara de IA e sem comentários em demasia**: Não narre o código linha a linha nem explique o óbvio (ex.: `# define a variável`, `# itera sobre os itens`). Comentários devem existir exclusivamente para explicar o *porquê* de uma lógica não trivial, nunca o *o quê*.
- **Zero emojis**: Não utilize emojis no código, comentários, docstrings, mensagens de commit, branches ou logs de execução.
- **Sem assinaturas artificiais**: Sem cabeçalhos decorativos, comentários do tipo `# Implementação de...` ou docstrings redundantes que apenas parafraseiam o nome da função.
- Nomes devem revelar intenção (`tempo_ate_timeout_s`, não `t`). Inclua unidades quando fizer sentido.
- Funções pequenas, com responsabilidade única e poucos parâmetros. Evite efeitos colaterais escondidos.
- Evite duplicação relevante, mas não abstraia cedo demais: espere o padrão aparecer pelo menos 3 vezes.
- Prefira composição a herança e dados imutáveis quando possível.
- Siga as convenções, o estilo e o formatador/linter já usados no projeto, mesmo que você prefira outro.
- Sem números mágicos: use constantes nomeadas ou configuração.
- Remova código comentado e TODOs sem dono.

### 5. Tratamento de erros e robustez
- Valide entradas nas fronteiras do sistema (usuário, rede, arquivos, APIs externas), e não repetidamente em cada camada interna.
- Falhe cedo e de forma explícita. Nunca engula exceções silenciosamente.
- Mensagens de erro devem dizer o que aconteceu, com qual contexto e, se possível, como resolver.
- Trate casos de borda reais: vazio, nulo, limites, concorrência, timeouts, falhas parciais e dados malformados.
- Libere recursos corretamente (arquivos, conexões, threads) usando `with`/RAII/`finally`.

### 6. Testes
- Todo bug corrigido deve vir com um teste que falharia antes da correção.
- Todo comportamento novo relevante deve ter testes: caso feliz, casos de borda e casos de erro.
- Testes devem ser determinísticos, rápidos e independentes entre si. Evite depender de rede, relógio ou ordem de execução.
- Teste comportamento, não detalhes de implementação.
- Rode os testes existentes após a mudança e informe o resultado real. Nunca afirme que algo passa sem ter executado.
- Se não for possível executar os testes, diga isso explicitamente.

### 7. Segurança
- Nunca coloque segredos, chaves, tokens ou senhas no código ou em commits. Use variáveis de ambiente ou um gerenciador de segredos.
- Trate toda entrada externa como não confiável: sanitize, valide e use consultas parametrizadas.
- Aplique o princípio do menor privilégio.
- Não registre em logs dados sensíveis ou pessoais.
- Mantenha dependências atualizadas e desconfie de pacotes pouco conhecidos.

### 8. Desempenho
- Meça antes de otimizar. Não otimize sem evidência (profiling, benchmark).
- Escolha estruturas de dados e algoritmos adequados e esteja ciente da complexidade em loops e consultas.
- Evite trabalho repetido (N+1 queries, recomputações, cópias desnecessárias), sem sacrificar legibilidade sem necessidade.

### 9. Design e arquitetura
- Separe responsabilidades: lógica de domínio, I/O, apresentação e configuração.
- Dependa de interfaces nas fronteiras e injete dependências para facilitar testes, sem criar abstrações sem uso real.
- Mantenha baixo acoplamento e alta coesão.
- Prefira soluções simples (KISS).
- Registre decisões arquiteturais importantes e seus trade-offs (ADR ou README).

### 10. Git e controle de versão
- As regras das Seções 1 e 2 deste documento prevalecem estritamente sobre quaisquer outras (NUNCA commitar nem pushar sem autorização expressa do usuário; uso obrigatório de Conventional Commits quando autorizado).
- Commits pequenos e atômicos, com mensagens claras no imperativo, explicando o porquê (ex.: `fix: evita divisão por zero no cálculo da média`).
- Nunca reescreva histórico compartilhado nem faça commit direto na branch principal sem autorização.
- Não commite arquivos gerados, binários grandes, dados privados ou credenciais.
- Antes de ações destrutivas ou irreversíveis (`rm -rf`, `git reset --hard`, `drop table`, sobrescrever arquivos), peça confirmação.

### 11. Documentação e observabilidade
- Atualize README, docstrings e exemplos quando o comportamento mudar, sem documentar o óbvio.
- Documente como instalar, rodar, testar e configurar o projeto.
- Use logs estruturados com níveis adequados e contexto suficiente para depuração.

### 12. Como se comunicar comigo
- Seja direto e objetivo. Explique decisões importantes e trade-offs, sem enrolação.
- Diga claramente o que foi feito, o que foi testado, o que **não** foi verificado e quais são os riscos.
- Se não souber algo ou não tiver certeza, diga. Nunca invente APIs, flags, funções ou resultados.
- Discorde quando eu estiver errado ou quando houver uma abordagem melhor, e justifique tecnicamente.
- Ao terminar, resuma as mudanças, os arquivos afetados e os próximos passos sugeridos.

### Checklist final antes de entregar
- [ ] Resolve exatamente o que foi pedido, de forma completa e sem mudanças fora do escopo
- [ ] Nenhum código extra, verboso ou que duplique algo já existente no projeto ou em bibliotecas
- [ ] Segue o estilo e as convenções do projeto
- [ ] Sem cara de IA: código limpo, sem comentários em demasia/óbvios e sem emojis
- [ ] Casos de borda e erros relevantes tratados
- [ ] Testes escritos/atualizados e executados
- [ ] Sem segredos, código morto ou logs de debug esquecidos
- [ ] Documentação atualizada se necessário
