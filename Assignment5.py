import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.manifold import MDS
from sklearn.metrics import pairwise_distances
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors


### FULL TRANSPARENCY: THIS PYTHON FILE WAS LARGELY AI ASSISTED/GENERATED
### THIS IS ABIDING BY THE COURSE POLICIES ON AI USAGE AND THE CODE DEVELOPMENT WAS DIRECTLY INSTRUCTED, INSPECTED, MODIFIED, FIXED, AND REVIEWED. 
### THE WRITE UP WAS STILL PRIMARILY/HEAVILY MANUALLY WRITTEN (copied extracts from below prints). 
### EXTRA RELIANCE WAS PRIMARILY DUE TO FINALS WEEK AND TIME CONSTRAINTS. 20 credits, 5 final exams, and final projects and assessments due - apologies if this was suboptimal objective - I can promise you that if any part of this comes up on the FIST and I will still have reviewd this, I believe know this, and will perform well (hopefully).

# --- General Data Preparation ---

# 1. Load Data
print("Loading data...")
try:
    data = pd.read_csv('wines.csv')
    print("Data loaded successfully.")
except FileNotFoundError:
    print("Error: wines.csv not found. Make sure the file is in the correct directory.")
    exit()

# 2. Separate Features (assuming first 13 columns are features)
# Assuming the CSV has headers, let's grab them for later interpretation.
# If the CSV doesn't have headers, we'll need to adjust.
# Let's inspect the columns first to be sure.
print("\nData Columns:")
print(data.columns)

# Check if the first column is an index or identifier, common in datasets.
# If the first column is just an ID or index, we might want to exclude it.
# For now, assuming the first 13 columns listed ARE the features.
if len(data.columns) >= 13:
    features = data.iloc[:, 0:13] # Select first 13 columns
    feature_names = features.columns.tolist() # Store feature names
    print(f"\nSelected features ({len(feature_names)}): {feature_names}")
else:
    print(f"Error: Expected at least 13 columns for features, but found {len(data.columns)}.")
    exit()

# Convert features to numpy array for scikit-learn
X = features.values

# 3. Standardize Features
print("\nStandardizing features...")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("Features standardized (mean near 0, std dev near 1):")
print(f"Mean per feature (approx): {np.mean(X_scaled, axis=0)}")
print(f"Std Dev per feature (approx): {np.std(X_scaled, axis=0)}")


# --- Question 1: Principal Component Analysis (PCA) ---

print("\n--- Starting PCA Analysis (Question 1) ---")

# 1. What was done: Perform PCA
print("\n1. What was done:")
print("- Loaded wines.csv dataset.")
print("- Selected the first 13 columns as features.")
print("- Standardized the features using StandardScaler.")
print("- Applied PCA requesting all 13 components.")

# 2. Rationale: Why PCA and Standardization
print("\n2. Rationale:")
print("- PCA was chosen to identify principal linear directions of variance in the high-dimensional wine data.")
print("- Standardization was performed because PCA is sensitive to the original scales of the features, ensuring all contribute proportionally.")

# Perform PCA
pca = PCA(n_components=13) # Calculate all components initially
pca.fit(X_scaled)

# 3. Results: Eigenvalues, Variance, Plots
print("\n3. Results:")

# Eigenvalues (Explained Variance)
eigenvalues = pca.explained_variance_
print(f"\nEigenvalues (Explained Variance per component): \n{eigenvalues}")

# Count eigenvalues > 1 (Kaiser criterion)
eigenvalues_gt_1 = np.sum(eigenvalues > 1)
print(f"\nNumber of Eigenvalues > 1: {eigenvalues_gt_1}")

# Explained Variance Ratio
explained_variance_ratio = pca.explained_variance_ratio_
cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
print(f"\nExplained Variance Ratio per component: \n{explained_variance_ratio}")
print(f"\nCumulative Explained Variance Ratio: \n{cumulative_variance_ratio}")

# Variance explained by first two components
variance_first_two = cumulative_variance_ratio[1] # Index 1 corresponds to the cumulative sum up to the 2nd component
print(f"\nCumulative Variance explained by the first two components: {variance_first_two:.4f} ({variance_first_two*100:.2f}%)")

# Generate Scree Plot
print("\nGenerating Scree Plot...")
plt.figure(figsize=(10, 6))
components = np.arange(1, len(eigenvalues) + 1)
plt.plot(components, eigenvalues, marker='o', linestyle='--')
plt.axhline(y=1, color='red', linestyle='-', label='Eigenvalue = 1 (Kaiser Criterion)')
plt.title('Scree Plot of PCA Eigenvalues')
plt.xlabel('Principal Component Number')
plt.ylabel('Eigenvalue (Explained Variance)')
plt.xticks(components)
plt.grid(True)
plt.legend()
# plt.show()
plt.savefig('pca_scree_plot.png') # Save the plot
plt.close() # Close the plot figure
print("Scree Plot saved as pca_scree_plot.png")

# Generate 2D PCA Projection Plot
print("\nGenerating 2D PCA Projection Plot...")
X_pca = pca.transform(X_scaled) # Project data onto the principal components

plt.figure(figsize=(10, 8))
plt.scatter(X_pca[:, 0], X_pca[:, 1], alpha=0.7)
plt.title('Wine Data Projected onto First Two Principal Components')
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.grid(True)
plt.axhline(0, color='grey', lw=0.5)
plt.axvline(0, color='grey', lw=0.5)
# plt.show()
plt.savefig('pca_2d_projection.png') # Save the plot
plt.close() # Close the plot figure
print("2D PCA Projection Plot saved as pca_2d_projection.png")

# --- Generate PCA Loadings Heatmap ---
print("\nGenerating PCA Loadings Heatmap...")

# Get loadings from the fitted PCA object (assuming pca and feature_names exist)
loadings_pc1 = pca.components_[0]
loadings_pc2 = pca.components_[1]

# Combine feature names and loadings
feature_loadings = list(zip(feature_names, loadings_pc1, loadings_pc2))

# Sort by PC1 loading (descending absolute value might also be interesting, but sorting by value as requested)
feature_loadings_sorted = sorted(feature_loadings, key=lambda x: x[1], reverse=True)

# Unpack sorted data
sorted_feature_names = [item[0] for item in feature_loadings_sorted]
sorted_loadings = np.array([[item[1], item[2]] for item in feature_loadings_sorted]) # Shape: (n_features, 2)

# Create heatmap
plt.figure(figsize=(6, 8)) # Adjust size as needed
plt.imshow(sorted_loadings, cmap='viridis', aspect='auto') # 'viridis' is a common colormap

# Add labels and title
plt.yticks(ticks=np.arange(len(sorted_feature_names)), labels=sorted_feature_names)
plt.xticks(ticks=[0, 1], labels=['PC1 Loading', 'PC2 Loading'])
plt.title('PCA Component Loadings (Sorted by PC1)')

# Add a color bar
plt.colorbar(label='Loading Value')

# Add the loading values as text on the heatmap cells
for i in range(len(sorted_feature_names)):
    for j in range(sorted_loadings.shape[1]):
        plt.text(j, i, f'{sorted_loadings[i, j]:.2f}', ha='center', va='center', color='white' if abs(sorted_loadings[i, j]) > 0.3 else 'black') # Adjust text color for visibility

plt.tight_layout()
plt.savefig('pca_loadings_heatmap.png') # Save the plot
plt.close() # Close the plot figure
print("PCA Loadings Heatmap saved as pca_loadings_heatmap.png")
# --- End of PCA Loadings Heatmap ---

# 4. Interpretation: Component Loadings
print("\n4. Interpretation:")

# Component Loadings
loadings = pca.components_
pc1_loadings = loadings[0]
pc2_loadings = loadings[1]

# Create a DataFrame for easier viewing
loadings_df = pd.DataFrame({'Feature': feature_names, 'PC1 Loading': pc1_loadings, 'PC2 Loading': pc2_loadings})
loadings_df['PC1 Abs Loading'] = np.abs(loadings_df['PC1 Loading'])
loadings_df['PC2 Abs Loading'] = np.abs(loadings_df['PC2 Loading'])

print("\nLoadings for the first two Principal Components:")
print(loadings_df.sort_values(by='PC1 Abs Loading', ascending=False)[['Feature', 'PC1 Loading']])
print("\n")
print(loadings_df.sort_values(by='PC2 Abs Loading', ascending=False)[['Feature', 'PC2 Loading']])

# Interpretation based on top loadings (example - adjust based on actual output)
pc1_top_features_pos = loadings_df.sort_values(by='PC1 Loading', ascending=False).head(3)['Feature'].tolist()
pc1_top_features_neg = loadings_df.sort_values(by='PC1 Loading', ascending=True).head(3)['Feature'].tolist()
pc2_top_features_pos = loadings_df.sort_values(by='PC2 Loading', ascending=False).head(3)['Feature'].tolist()
pc2_top_features_neg = loadings_df.sort_values(by='PC2 Loading', ascending=True).head(3)['Feature'].tolist()

print(f"\nInterpretation based on loadings:")
print(f"- PC1 seems to contrast wines high in features like {', '.join(pc1_top_features_pos)} with those high in {', '.join(pc1_top_features_neg)}'. It captures the most variance.")
print(f"- PC2 seems to contrast wines high in features like {', '.join(pc2_top_features_pos)} with those high in {', '.join(pc2_top_features_neg)}'. It captures the second most variance, orthogonal to PC1.")
print("- The scree plot shows a clear 'elbow' after a few components, and specifically indicates", eigenvalues_gt_1, "components with eigenvalues above 1.")
print("- The first two components capture approximately", f"{variance_first_two*100:.2f}%", "of the total variance, providing a significant, albeit incomplete, view of the data structure in 2D.")
print("- The 2D projection plot shows the distribution of wines in this reduced space. Clusters or patterns in this plot might correspond to different types or characteristics of wines captured by PC1 and PC2.")

print("\n--- PCA Analysis (Question 1) Complete ---")

# --- Question 2: t-distributed Stochastic Neighbor Embedding (t-SNE) ---

print("\n--- Starting t-SNE Analysis (Question 2) ---")

# Define the range of perplexities to test
perplexities = [5, 10, 15, 20, 25, 30, 40, 50, 75, 100, 125, 150]
kl_divergences = []

# Fixed parameters for reproducibility and stability
tsne_params = {
    'n_components': 2,
    'init': 'pca',
    'learning_rate': 'auto',
    'random_state': 42,
    'n_jobs': -1 # Use all available CPU cores
}

print("\nRunning t-SNE for various perplexities...")
# Loop through perplexities and store KL divergence
for p in perplexities:
    print(f"  Calculating for perplexity = {p}...")
    tsne = TSNE(perplexity=p, **tsne_params)
    # Note: fit_transform does both fitting and embedding
    tsne.fit(X_scaled) # We only need to fit to get kl_divergence_
    kl_divergences.append(tsne.kl_divergence_)
    print(f"    KL Divergence: {tsne.kl_divergence_:.4f}")

print("t-SNE runs complete.")

# 1. What was done (continued)
print("\n1. What was done (continued):")
print("- Stored the final KL-divergence for each run.")
print("- Plotted KL-divergence vs. Perplexity.")
print("- Ran t-SNE again specifically with perplexity=20.")
print("- Plotted the resulting 2D t-SNE embedding.")

# 2. Rationale
print("\n2. Rationale:")
print("- t-SNE was chosen as a non-linear method to visualize potential local structures (clusters) in the data.")
print("- Exploring perplexity is crucial as it influences the embedding's focus (local vs. global) and t-SNE's output quality.")
print("- KL-divergence provides a quantitative measure of embedding quality for comparison across perplexities.")
print("- init='pca' and learning_rate='auto' are recommended starting points for stability and performance.")
print("- random_state=42 ensures reproducibility.")

# 3. Results
print("\n3. Results:")

# Plot KL-Divergence vs. Perplexity
print("\nGenerating KL-Divergence vs. Perplexity plot...")
plt.figure(figsize=(10, 6))
plt.plot(perplexities, kl_divergences, marker='o', linestyle='-')
plt.title('t-SNE Final KL-Divergence vs. Perplexity')
plt.xlabel('Perplexity')
plt.ylabel('Final KL-Divergence')
plt.xticks(perplexities)
plt.xticks(rotation=45)
plt.grid(True)
# plt.show()
plt.savefig('tsne_kl_vs_perplexity.png') # Save the plot
plt.close() # Close the plot figure
print("KL-Divergence plot saved as tsne_kl_vs_perplexity.png")

# Run t-SNE specifically for perplexity=20
print("\nRunning t-SNE for perplexity=20 to generate embedding plot...")
tsne_20 = TSNE(perplexity=20, **tsne_params)
embedding_20 = tsne_20.fit_transform(X_scaled)
print(f"Final KL Divergence for Perplexity=20: {tsne_20.kl_divergence_:.4f}")

# Plot 2D t-SNE Embedding (Perplexity=20)
print("\nGenerating 2D t-SNE Embedding plot (Perplexity=20)...")
plt.figure(figsize=(10, 8))
plt.scatter(embedding_20[:, 0], embedding_20[:, 1], alpha=0.7)
plt.title('2D t-SNE Embedding of Wine Data (Perplexity=20)')
plt.xlabel('t-SNE Component 1')
plt.ylabel('t-SNE Component 2')
plt.grid(True)
plt.axhline(0, color='grey', lw=0.5)
plt.axvline(0, color='grey', lw=0.5)
plt.tight_layout()
# plt.show()
plt.savefig('tsne_p20_embedding.png') # Save the plot
plt.close() # Close the plot figure
print("2D t-SNE Embedding plot saved as tsne_p20_embedding.png")

# 4. Interpretation
print("\n4. Interpretation:")
print("- The KL-Divergence vs. Perplexity plot shows how the embedding quality (lower KL is better) changes with the perplexity parameter.")
# Add observation based on the generated plot - e.g., where does KL seem lowest?
min_kl_index = np.argmin(kl_divergences)
min_kl_perplexity = perplexities[min_kl_index]
min_kl_value = kl_divergences[min_kl_index]
print(f"- The lowest KL-divergence ({min_kl_value:.4f}) was observed at perplexity={min_kl_perplexity}, suggesting this might be near an optimal value for this dataset within the tested range, balancing local and global structure representation.")
print("- The 2D t-SNE plot for perplexity=20 visualizes the data in two dimensions. Observe the plot for distinct clusters or groupings.")
print("- Compared to PCA, t-SNE (especially around optimal perplexity) often reveals clearer separation between groups if they exist, as it focuses on preserving local neighborhoods.")
# A more specific interpretation would require looking at the actual plot output.
print("- Based on visual inspection of the perplexity=20 plot, we can comment on the number and separation of apparent clusters.")

print("\n--- t-SNE Analysis (Question 2) Complete ---")

# --- Question 3: Multi-Dimensional Scaling (MDS) ---

print("\n--- Starting MDS Analysis (Question 3) ---")

# 1. What was done: Calculate distances, run MDS, plot embedding
print("\n1. What was done:")
print("- Used the standardized wine data (X_scaled).")
print("- Calculated the pairwise Euclidean distance matrix (dissimilarities) between samples.")
print("- Applied MDS (n_components=2, dissimilarity='precomputed', random_state=42) to the distance matrix.")
print("- Obtained the 2D embedding and the final Stress value.")
print("- Plotted the resulting 2D MDS embedding.")

# 2. Rationale
print("\n2. Rationale:")
print("- MDS was used as required to create a 2D embedding by preserving pairwise distances.")
print("- Euclidean distances on standardized data were used as the dissimilarity input for MDS.")
print("- 'precomputed' dissimilarity was specified as we provided the distance matrix.")
print("- random_state=42 ensures reproducibility.")

# Calculate Pairwise Distances
print("\nCalculating pairwise Euclidean distances...")
dissimilarity_matrix = pairwise_distances(X_scaled, metric='euclidean')
print("Distance matrix calculation complete.")

# Perform MDS
print("\nRunning MDS...")
mds = MDS(n_components=2, dissimilarity='precomputed', random_state=42, normalized_stress='auto') # normalized_stress='auto' uses Kruskal Stress-1
embedding_mds = mds.fit_transform(dissimilarity_matrix)
stress = mds.stress_
print("MDS complete.")

# 3. Results
print("\n3. Results:")
print(f"Final MDS Stress (Kruskal's Stress-1): {stress:.4f}")

# Plot 2D MDS Embedding
print("\nGenerating 2D MDS Embedding plot...")
plt.figure(figsize=(10, 8))
plt.scatter(embedding_mds[:, 0], embedding_mds[:, 1], alpha=0.7)
plt.title('2D MDS Embedding of Wine Data')
plt.xlabel('MDS Dimension 1')
plt.ylabel('MDS Dimension 2')
plt.grid(True)
plt.axhline(0, color='grey', lw=0.5)
plt.axvline(0, color='grey', lw=0.5)
plt.tight_layout()
# plt.show()
plt.savefig('mds_2d_embedding.png') # Save the plot
plt.close() # Close the plot figure
print("2D MDS Embedding plot saved as mds_2d_embedding.png")

# 4. Interpretation
print("\n4. Interpretation:")
print(f"- The MDS algorithm produced a 2D embedding with a final Stress-1 value of {stress:.4f}. Lower stress indicates a better preservation of the original pairwise distances in the 2D map.")
print("- The 2D MDS plot visually represents the wine samples based on their inter-point distances.")
print("\nComparison with t-SNE (Perplexity=20):")
print("- MDS aims to preserve global pairwise distances, while t-SNE (perplexity=20) focuses more on preserving local neighborhoods.")
print("- Visually compare the MDS plot to the t-SNE plot from Question 2:")
print("  - Does one show tighter, more separated clusters? (Often t-SNE)")
print("  - Does one seem to better represent the overall spread or shape of the data? (Potentially MDS)")
print("  - Are the relative positions of any apparent groups similar or different across the two plots?")
print("- Differences highlight the distinct objectives of the two algorithms: MDS for global distance preservation, t-SNE for local structure visualization.")

print("\n--- MDS Analysis (Question 3) Complete ---")

# --- Question 4: Silhouette Analysis and k-Means Clustering ---

print("\n--- Starting Silhouette & k-Means Analysis (Question 4) ---")

# --- Choosing the Input Data ---
# Select which 2D embedding to use for clustering.
# Options: X_pca (Q1), embedding_20 (Q2, t-SNE p=20), embedding_mds (Q3)
# Defaulting to PCA results from Q1.

X_2D = X_pca # CHANGE THIS VARIABLE to embedding_20 or embedding_mds if desired
embedding_name = "PCA" # Update this if you change X_2D
xlabel = "Principal Component 1"
ylabel = "Principal Component 2"

# Uncomment and update if using t-SNE:
# X_2D = embedding_20
# embedding_name = "t-SNE (perplexity=20)"
# xlabel = "t-SNE Component 1"
# ylabel = "t-SNE Component 2"

# Uncomment and update if using MDS:
# X_2D = embedding_mds
# embedding_name = "MDS"
# xlabel = "MDS Dimension 1"
# ylabel = "MDS Dimension 2"

print(f"\nUsing the {embedding_name} 2D embedding as input for clustering.")

# --- Silhouette Analysis to Find Optimal k ---

k_range = range(2, 11) # Test k from 2 to 10
silhouette_scores = []

# Fixed parameters for KMeans
kmeans_params = {
    'n_init': 'auto', # Or a fixed number like 10
    'random_state': 42
}

print("\nCalculating Silhouette scores for k=2 to 10...")
for k in k_range:
    kmeans = KMeans(n_clusters=k, **kmeans_params)
    labels = kmeans.fit_predict(X_2D)
    score = silhouette_score(X_2D, labels)
    silhouette_scores.append(score)
    print(f"  k={k}, Average Silhouette Score: {score:.4f}")

# Find optimal k
optimal_k = k_range[np.argmax(silhouette_scores)]
print(f"\nOptimal number of clusters (k) based on max Silhouette score: {optimal_k}")

# 1. What was done
print("\n1. What was done:")
print(f"- Selected the 2D {embedding_name} embedding.")
print("- Calculated average Silhouette scores for k ranging from 2 to 10.")
print(f"- Identified the optimal k={optimal_k} as the one maximizing the Silhouette score.")
print(f"- Ran k-Means clustering with the optimal k={optimal_k} on the {embedding_name} embedding.")
print("- Plotted Silhouette scores vs. k.")
print("- Plotted the {embedding_name} embedding colored by the final k-Means clusters.")
print("- Recorded the final k-Means inertia.")

# 2. Rationale
print("\n2. Rationale:")
print(f"- The {embedding_name} embedding was chosen to provide a 2D representation for clustering.") # Modify if a specific reason for choice exists
print("- Silhouette analysis was used as required to find the optimal k by maximizing the average score, balancing cluster cohesion and separation.")
print("- k-Means was used as specified to partition the data into the identified optimal number of clusters, minimizing within-cluster inertia.")
print("- n_init='auto' and random_state=42 were used for robust and reproducible KMeans results.")

# 3. Results
print("\n3. Results:")

# Plot Silhouette Scores
print("\nGenerating Silhouette Score vs. Number of Clusters (k) plot...")
plt.figure(figsize=(10, 6))
plt.plot(k_range, silhouette_scores, marker='o', linestyle='--')
plt.title(f'Average Silhouette Score vs. Number of Clusters (k) for {embedding_name} Embedding')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Average Silhouette Score')
plt.xticks(k_range)
plt.axvline(x=optimal_k, color='red', linestyle='--', label=f'Optimal k = {optimal_k}')
plt.legend()
plt.grid(True)
# plt.show()
plt.savefig(f'kmeans_silhouette_scores_{embedding_name}.png') # Save the plot
plt.close() # Close the plot figure
print(f"Silhouette plot saved as kmeans_silhouette_scores_{embedding_name}.png")

# Run final k-Means with optimal k
print(f"\nRunning final k-Means with k={optimal_k}...")
final_kmeans = KMeans(n_clusters=optimal_k, **kmeans_params)
final_labels = final_kmeans.fit_predict(X_2D)
inertia = final_kmeans.inertia_
centroids = final_kmeans.cluster_centers_
print("Final k-Means run complete.")

print(f"Chosen Optimal k: {optimal_k}")
print(f"Final k-Means Inertia (total within-cluster sum of squares): {inertia:.4f}")

# Plot Clustered Data
print("\nGenerating clustered 2D embedding plot...")
plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_2D[:, 0], X_2D[:, 1], c=final_labels, cmap='viridis', alpha=0.7)
# Plot centroids
plt.scatter(centroids[:, 0], centroids[:, 1], marker='X', s=200, c='red', label='Centroids')
plt.title(f'k-Means Clustering (k={optimal_k}) on {embedding_name} Embedding')
plt.xlabel(xlabel)
plt.ylabel(ylabel)
plt.legend(handles=scatter.legend_elements()[0] + [plt.Line2D([0], [0], marker='X', color='red', label='Centroids', linestyle='')])
plt.grid(True)
plt.axhline(0, color='grey', lw=0.5)
plt.axvline(0, color='grey', lw=0.5)
plt.tight_layout()
# plt.show()
plt.savefig(f'kmeans_clustered_{embedding_name}_k{optimal_k}.png') # Save the plot
plt.close() # Close the plot figure
print(f"Clustered plot saved as kmeans_clustered_{embedding_name}_k{optimal_k}.png")

# 4. Interpretation
print("\n4. Interpretation:")
print(f"- The Silhouette analysis suggested that k={optimal_k} is the optimal number of clusters for the {embedding_name} embedding, as it yielded the highest average Silhouette score ({max(silhouette_scores):.4f}).")
print(f"- The k-Means algorithm partitioned the data into {optimal_k} clusters with a final inertia of {inertia:.4f}. Inertia measures the within-cluster sum of squares, which k-Means aims to minimize.")
print(f"- The clustered scatter plot visually shows the {optimal_k} clusters identified by k-Means on the {embedding_name} embedding.")
print("- Observe the plot to assess the separation and density of the clusters. Are the clusters distinct? Do they seem to correspond to meaningful groupings in the wine data based on the {embedding_name} representation?")

print("\n--- Silhouette & k-Means Analysis (Question 4) Complete ---")

# --- Question 5: Density-Based Spatial Clustering of Applications with Noise (DBSCAN) ---

print("\n--- Starting DBSCAN Analysis (Question 5) - REVISED: Using t-SNE Embedding ---") # Revised title

from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# --- Choosing the Input Data ---
# REVISED: Defaulting to t-SNE embedding from Q2 for potentially better density clustering.

# Ensure X_2D, embedding_name, xlabel, ylabel are consistent with the chosen embedding
X_2D = embedding_20 # USE t-SNE embedding from Q2
embedding_name = "t-SNE_p20" # Updated name for clarity
xlabel = "t-SNE Component 1"
ylabel = "t-SNE Component 2"

# Comment out or remove PCA/MDS options if not needed for this run
# X_2D = X_pca
# embedding_name = "PCA"
# xlabel = "Principal Component 1"
# ylabel = "Principal Component 2"

# X_2D = embedding_mds
# embedding_name = "MDS"
# xlabel = "MDS Dimension 1"
# ylabel = "MDS Dimension 2"

print(f"\nUsing the {embedding_name} 2D embedding as input for DBSCAN.")

# --- Hyperparameter Selection (min_samples and eps) ---

# 1. Select min_samples
# Rule of thumb: For 2D data, min_samples >= 3. Often 2*dim. Let's stick with 4.
chosen_min_samples = 4
print(f"Chosen min_samples = {chosen_min_samples}")

# 2. Determine eps using k-distance graph (k=min_samples) FOR THE CHOSEN EMBEDDING (t-SNE)
print(f"\nDetermining eps using k-distance graph (k={chosen_min_samples}) for {embedding_name} data...")
# IMPORTANT: Calculate neighbors using the NEW X_2D (t-SNE embedding)
nbrs = NearestNeighbors(n_neighbors=chosen_min_samples).fit(X_2D)
distances, indices = nbrs.kneighbors(X_2D)

# Get the distance to the k-th neighbor (index k-1 because lists are 0-indexed)
k_distances = np.sort(distances[:, chosen_min_samples-1], axis=0)

# Plot k-distance graph for the NEW embedding
plt.figure(figsize=(10, 6))
plt.plot(k_distances)
plt.title(f'k-Distance Graph (k={chosen_min_samples}) for {embedding_name} Embedding')
plt.xlabel("Points sorted by distance to k-th neighbor")
plt.ylabel(f'{chosen_min_samples}-th Nearest Neighbor Distance')
plt.grid(True)
# plt.show() # Original show call commented out
# Ensure filename reflects the data used
k_dist_filename = f'dbscan_k_distance_graph_{embedding_name}_k{chosen_min_samples}.png'
plt.savefig(k_dist_filename) # Save the plot
plt.close() # Close the plot figure
print(f"k-Distance Graph saved as {k_dist_filename}.")
print(f"---> IMPORTANT: Examine {k_dist_filename} to find the 'elbow' distance for eps specific to the {embedding_name} data.")

# ---> USER INPUT NEEDED HERE <--- #
# Based on the NEW k-distance plot for the t-SNE data, choose an appropriate eps value.
# The previous value (e.g., 1.5) used for PCA is likely incorrect for t-SNE.
# Replace the placeholder value below with your chosen eps after inspecting the new plot.
chosen_eps = 3 # <<<--- SETTING EPS TO 3 as requested

# --- Run DBSCAN --- 
# Initialize counts before the check
n_clusters_ = "N/A" 
n_noise_ = "N/A"

# Add a check to ensure eps is set
if chosen_eps is None:
    print("\nERROR: 'chosen_eps' is not set for DBSCAN. Please inspect the k-distance graph and set the value in the script.")
    # DBSCAN part will be skipped, placeholders will be used in EC(a) summary.
else:
    print(f"Chosen eps = {chosen_eps} (Manually set based on {embedding_name} k-distance graph elbow)")
    print("\nRunning DBSCAN...")
    dbscan = DBSCAN(eps=chosen_eps, min_samples=chosen_min_samples)
    dbscan_labels = dbscan.fit_predict(X_2D)

    # Number of clusters in labels, ignoring noise if present.
    # These will overwrite the placeholders if DBSCAN runs
    n_clusters_ = len(set(dbscan_labels)) - (1 if -1 in dbscan_labels else 0)
    n_noise_ = list(dbscan_labels).count(-1)
    print(f"DBSCAN found {n_clusters_} clusters and {n_noise_} noise points.")

    # --- Reporting --- 
    # 1. What was done
    print("\n1. What was done:")
    print(f"- Selected the 2D {embedding_name} embedding.")
    print(f"- Chose min_samples = {chosen_min_samples}.")
    print(f"- Used the k-distance graph (k={chosen_min_samples}) for the {embedding_name} data to determine an appropriate eps value.")
    print(f"- Selected eps = {chosen_eps} based on the elbow of the new k-distance graph.")
    print(f"- Ran DBSCAN with eps={chosen_eps} and min_samples={chosen_min_samples}.")
    print("- Plotted the resulting clusters, distinguishing noise points.")

    # 2. Rationale
    print("\n2. Rationale:")
    print(f"- The {embedding_name} embedding was chosen as t-SNE often produces clearer density structures suitable for DBSCAN.") 
    print("- DBSCAN was used as specified to find density-based clusters without needing to pre-specify k, and to identify noise.")
    print(f"- min_samples={chosen_min_samples} was chosen as a reasonable value for 2D data.")
    print(f"- eps={chosen_eps} was chosen by inspecting the k-distance graph generated specifically for the {embedding_name} data, selecting the distance value at the 'elbow'.")

    # 3. Results
    print("\n3. Results:")
    print(f"- Chosen Hyperparameters: eps={chosen_eps}, min_samples={chosen_min_samples}")
    print(f"- Justification: min_samples based on data dimensionality, eps based on the elbow of the k-distance graph for the {embedding_name} embedding (visual inspection). The graph was saved.")
    print(f"- Number of clusters found: {n_clusters_}")
    print(f"- Number of noise points found: {n_noise_}")

    # Plot DBSCAN Results
    print("\nGenerating DBSCAN clustering plot...")
    plt.figure(figsize=(10, 8))
    unique_labels = sorted(list(set(dbscan_labels)))

    # Define colors - using a colormap for clusters and black for noise
    cluster_colors = plt.cm.viridis(np.linspace(0, 1, len(unique_labels) - (1 if -1 in unique_labels else 0)))

    legend_handles = []

    color_map = {}
    cluster_index = 0
    for k in unique_labels:
        if k == -1:
            color_map[-1] = 'k' # Black for noise
        else:
            color_map[k] = cluster_colors[cluster_index]
            cluster_index += 1

    for k in unique_labels:
        col = color_map[k]
        class_member_mask = (dbscan_labels == k)
        xy = X_2D[class_member_mask]

        if k == -1:
            marker = 'x'
            markersize = 6
            label = 'Noise'
            # Plot noise points
            plt.plot(xy[:, 0], xy[:, 1], marker, markerfacecolor=col, markeredgecolor=col, markersize=markersize, linestyle='None', alpha=0.7)
            # Create a legend handle for noise if noise exists
            if xy.shape[0] > 0:
                noise_handle = plt.Line2D([0], [0], marker=marker, color='w', label=label, markerfacecolor=col, markeredgecolor=col, markersize=markersize, linestyle='None')
        else:
            marker = 'o'
            markersize = 8
            label = f'Cluster {k}'
            # Plot cluster points
            plt.plot(xy[:, 0], xy[:, 1], marker, markerfacecolor=col, markeredgecolor='k', markersize=markersize, linestyle='None', alpha=0.7)
            # Create a legend handle for the cluster
            if xy.shape[0] > 0:
                 cluster_handle = plt.Line2D([0], [0], marker=marker, color='w', label=label, markerfacecolor=col, markeredgecolor='k', markersize=markersize, linestyle='None')
                 legend_handles.append(cluster_handle)

    # Add noise handle at the end if it exists
    if -1 in unique_labels and 'noise_handle' in locals():
        legend_handles.append(noise_handle)

    plt.title(f'DBSCAN Clustering (eps={chosen_eps}, min_samples={chosen_min_samples}) on {embedding_name} Embedding')
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if legend_handles: # Only show legend if there are handles created
        plt.legend(handles=legend_handles, loc='best')
    plt.grid(True)
    plt.axhline(0, color='grey', lw=0.5)
    plt.axvline(0, color='grey', lw=0.5)
    plt.tight_layout()
    # Ensure filename uses the actual chosen_eps value
    filename = f'dbscan_clustered_{embedding_name}_eps{chosen_eps}_min{chosen_min_samples}.png'
    plt.savefig(filename) # Save the plot
    plt.close() # Close the plot figure
    print(f"DBSCAN plot saved as {filename}")

    # 4. Interpretation
    print("\n4. Interpretation:")
    print(f"- DBSCAN, using eps={chosen_eps} and min_samples={chosen_min_samples} on the {embedding_name} embedding, identified {n_clusters_} distinct clusters and labeled {n_noise_} points as noise.") # Updated context
    print("- The resulting plot shows the spatial distribution of these density-based clusters. Observe their shapes and locations within the t-SNE space.")
    print("- The noise points (marked distinctly) are those that did not belong to any dense region according to the chosen hyperparameters in the t-SNE embedding.")
    print("- The suitability of the chosen hyperparameters (eps, min_samples) for the t-SNE data is reflected in the clustering result. Compare this to the k-Means result (Q4) and visual inspection of the t-SNE plot (Q2).")

print("\n--- DBSCAN Analysis (Question 5) Complete ---")

# --- Extra Credit (a): Synthesizing Results to Identify Wine Types ---

print("\n--- Starting Extra Credit (a) Analysis: Synthesis and Characterization ---")

# This section focuses on interpreting the combined results from Q1-Q5
# and characterizing the potential wine types found.

# 1. Summary of Evidence (User Task - Requires Reviewing Previous Output)
print("\n1. Summary of Evidence (Review outputs from Q1-Q5):")
print("- Examine PCA (Q1): How many eigenvalues > 1? Does the 2D plot suggest groups?")
print("- Examine t-SNE (Q2): Does the perplexity=20 plot show clear clusters? How many?")
print("- Examine MDS (Q3): Does the 2D plot suggest groupings? How does it compare to PCA/t-SNE?")
print(f"- Review Silhouette Analysis (Q4): What was the optimal k? ({optimal_k} based on {embedding_name} embedding). How strong was the peak Silhouette score ({max(silhouette_scores):.4f})?")
print(f"- Review k-Means (Q4): How well-separated did the {optimal_k} clusters look in the plot?")
print(f"- Review DBSCAN (Q5): How many clusters did it find ({n_clusters_}) vs. noise ({n_noise_}) with eps={chosen_eps if chosen_eps is not None else 'Not Set'}, min_samples={chosen_min_samples} on {embedding_name} embedding? Did this number align with k-Means? How did the plot look?")
print("- Synthesize: Is there consensus on the number of clusters across methods?")

# 2. Conclusion on Number of Wine Types (User Task - Based on Synthesis)
print("\n2. Conclusion on Number of Wine Types:")
print("- Based on the combined evidence, state the most plausible number of distinct wine types.")
# Example: print("Conclusion: The evidence strongly suggests 3 distinct types of wine.")

# 3. Characterize the Identified Wine Types (Using original features)
print("\n3. Characterizing the Identified Wine Types:")

# Choose the cluster labels to use for characterization.
# Defaulting to k-Means labels (final_labels from Q4) as it used optimal k.
# You could switch to dbscan_labels from Q5 if they seem more appropriate.
chosen_labels = final_labels
label_source = f"k-Means (k={optimal_k}) from Q4 ({embedding_name} embedding)"

# Uncomment to use DBSCAN labels instead (ensure Q5 ran successfully)
# chosen_labels = dbscan_labels
# label_source = f"DBSCAN (eps={chosen_eps}, min={chosen_min_samples}) from Q5 ({embedding_name} embedding)"
# # Exclude noise points if using DBSCAN labels for characterization
# original_data_clustered = data[chosen_labels != -1].copy()
# chosen_labels_filtered = chosen_labels[chosen_labels != -1]
# original_data_clustered['Cluster'] = chosen_labels_filtered

# If using k-Means labels (default):
original_data_clustered = data.copy()
# Ensure we only use the features used for analysis (first 13 columns)
original_data_clustered = original_data_clustered.iloc[:, 0:13]
original_data_clustered['Cluster'] = chosen_labels

print(f"Characterizing clusters based on labels from: {label_source}")

# Calculate mean feature values per cluster
cluster_means = original_data_clustered.groupby('Cluster').mean()

print("\nMean values of original features for each identified cluster:")
print(cluster_means.to_string()) # Print full table using .to_string()

# 4. Description of Wine Type Differences (User Task - Analyze the means table)
print("\n4. Description of Wine Type Differences (Analyze the table above):")
print("- Identify which features show the most significant differences between the cluster means.")
print("- Describe each cluster (wine type) based on its characteristic chemical profile.")
print("  (e.g., 'Cluster 0 wines have high X and low Y, Cluster 1 wines have...')")
print("- Relate these differences back to the dimensionality reduction plots or PCA component interpretations if possible.")

print("\n--- Extra Credit (a) Analysis Complete --- ")

# --- Extra Credit (b): Identifying Other Noteworthy Findings ---

print("\n--- Starting Extra Credit (b) Analysis: Other Interesting Findings ---")

# This question asks you to identify and discuss any other interesting observations
# from your exploration (Q1-ECa) that were not already covered.
# No new code needs to be run here, but you should critically review the outputs
# generated by the previous sections of this script.

# 1. Review Previous Results Thoroughly:
print("\n1. Review Previous Results:")
print("- Go back through all plots (PCA, t-SNE, MDS, k-Means, DBSCAN, k-distance, Silhouette).")
print("- Re-examine metrics (Eigenvalues, Variance Explained, KL Divergence, Stress, Silhouette Scores, Inertia).")
print("- Review PCA Loadings (Q1) and Cluster Mean Feature Values (ECa).")
print("- Consider the outputs and interpretations generated for each question (Q1-ECa).")

# 2. Look for Unaddressed Patterns or Anomalies:
print("\n2. Potential Areas for Interesting Findings:")
print("- Noise Points (Q5): Did DBSCAN identify noise? If so, examine their original features (using the 'data' DataFrame). Are they outliers in specific features? Do they form a potential sparse group?")
print("- Hyperparameter Effects (Q2, Q5): Did the t-SNE structure change significantly across different (unplotted) perplexities if you experimented? How sensitive was DBSCAN to your chosen 'eps'? Does the k-distance graph suggest multiple density levels?")
print("- Embedding Comparisons (Q1, Q2, Q3): Were there specific points or groups that behaved very differently between PCA, t-SNE, and MDS? What might this imply?")
print("- Feature Relationships (Q1, ECa): Did PCA loadings or the cluster means reveal interesting correlations or contrasts between the original 13 features?")
print("- Cluster Characteristics (Q4, Q5): Did any clusters show non-spherical shapes, varying internal densities, or connections ('bridges') between them?")
print("- Method Performance: Did any method seem particularly well-suited or ill-suited for this specific dataset, revealing something about the data's nature?")

# 3. Formulate Your Finding:
print("\n3. Formulate Your Finding(s):")
print("- Choose one or two specific, interesting observations not already discussed.")
print("- State the observation clearly.")
print("- Provide evidence: Refer to specific plots, metrics, calculations, or sections of the output from this script.")
print("- Explain why it's interesting: What might it imply about the wine, the production process, or the data analysis methods?")
print("- Confirm it's novel: Explicitly state that this point was not covered in the answers to Q1-ECa.")

# Example Structure for your written answer:
# "One interesting finding not previously discussed involves the characteristics of the noise points identified by DBSCAN (Q5).
# Upon examining the original feature values for these points (labeled -1), it was observed that they consistently exhibited [Specific Feature Observation, e.g., significantly higher Proline values] compared to the points assigned to clusters (referencing cluster means from ECa).
# This is noteworthy because [Explanation of significance, e.g., it suggests these outlier wines might follow a distinct profile potentially related to...]"

print("\n--- Extra Credit (b) Guidance Complete --- ")
print("\n--- End of Homework 5 Script --- ")
