"""RAG building blocks for the Policy Retrieval Agent: loaders, chunker,
embedder, vector store, routing, evaluation. These are infrastructure used BY
the agent (in pa_system.agents.policy_retrieval), kept separate so the agent
stays a thin orchestrator over swappable parts."""
