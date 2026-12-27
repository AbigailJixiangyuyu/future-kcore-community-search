# Future k-core Community Search over Temporal Graphs

This repository implements **CoPGen**, the framework we propose in our paper
for future *k*-core community search (FCMS).

Given a query vertex and a threshold *k*, CoPGen predicts the connected
*k*-core containing that vertex in the next snapshot of a temporal graph.
It uses historical snapshots to estimate future vertex coreness, then uses
these estimates to identify community members and generate the edges between them.
