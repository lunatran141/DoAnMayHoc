# BANG CLUSTERING 
import numpy as np
from collections import deque, defaultdict
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# REGION NODE (TREE STRUCTURE)
class Region:
    def __init__(self, bounds, indices, level=0, parent=None,region_id=None):
        self.bounds = bounds              # khoảng không gian của region [(min,max),...]
        self.indices = indices            # index của data point nằm trong region
        self.level = level                # level trong cây (hierarchy)
        self.parent = parent              # node cha
        self.children = []                # node con (sau khi split)
        self.region_id = region_id
    # Tính thể tích region
    def volume(self):
        v = 1
        for low, high in self.bounds:
            v *= max(high - low, 1e-9)   # tránh chia cho 0
        return v

    # Tính mật độ
  
    def density(self):
        """Mật độ = số điểm / thể tích (theo đúng công thức BANG: D_B = P_B / V_B)"""
        return len(self.indices) / self.volume()

    # Kiểm tra có phải leaf node không
    def is_leaf(self):
        return len(self.children) == 0
class GridDirectory:
    """
    Thành phần quan trọng trong BANG:
    - chia không gian thành lưới (grid)
    - ánh xạ point → region nhanh bằng binary 
    """
    def __init__(self, n_bins=10):
        self.n_bins = n_bins
        self.scales = None

    def fit(self, X):
        self.scales = []
        for i in range(X.shape[1]):
            minv, maxv = X[:, i].min(), X[:, i].max()
            bins = np.linspace(minv, maxv, self.n_bins + 1)
            self.scales.append(bins)

    def map_point(self, x):
        coords = []
        for dim, bins in enumerate(self.scales):
            idx = np.searchsorted(bins, x[dim]) - 1
            idx = np.clip(idx, 0, len(bins)-2)
            coords.append(idx)
        return tuple(coords)

# BANG STRUCTURE (TREE + SPLIT)
class BANGStructure:
    def __init__(self, pmax=10, max_depth=10,n_bins=10):
        self.pmax = pmax                  # max point trong 1 region
        self.max_depth = max_depth        # độ sâu tối đa
        self.root = None                  # root region
        self.leaves = []                  # danh sách region cuối
        self.directory = GridDirectory(n_bins)
        self.regions = []
        self.blocks = []
        
    # Build tree structure
    def build(self, X):
        """Build BANG tree: grid mapping → region tạo → recursive split"""
        self.directory.fit(X)

        grid = defaultdict(list)

        # map point → grid
        for i, x in enumerate(X):
            key = self.directory.map_point(x)
            grid[key].append(i)

        # tạo region từ grid
        for key, idxs in grid.items():
            bounds = []
            for dim, k in enumerate(key):
                bins = self.directory.scales[dim]
                bounds.append((bins[k], bins[k+1]))

            region = Region(bounds, idxs, level=0, region_id=key)
            self.regions.append(region)

        # nested split (multi-level)
        for r in self.regions:
            self._split(r, X)

    # Recursive splitting (quan trọng nhất của BANG)
    def _split(self, region, X):
        """
        Recursive split (quan trọng nhất của BANG):
        - dừng khi region đủ nhỏ (≤ pmax) hoặc đạt max_depth
        - split theo dimension dài nhất (median)
        - đây là cơ chế tạo nested grid hierarchy
        """
        # Nếu đạt điều kiện dừng → lưu leaf
        if len(region.indices) <= self.pmax or region.level >= self.max_depth:
            self.leaves.append(region)
            return

        # chọn dimension dài nhất để split
        lengths = [high - low for low, high in region.bounds]
        split_dim = np.argmax(lengths)

        values = X[region.indices, split_dim]
        mid = np.median(values)

        low, high = region.bounds[split_dim]

        left_bounds = list(region.bounds)
        right_bounds = list(region.bounds)

        left_bounds[split_dim] = (low, mid)
        right_bounds[split_dim] = (mid, high)

        left_indices = []
        right_indices = []

        # phân data vào 2 vùng
        for idx in region.indices:
            if X[idx][split_dim] <= mid:
                left_indices.append(idx)
            else:
                right_indices.append(idx)
        #tránh region rỗng
        if len(left_indices) == 0 or len(right_indices) == 0:
            self.leaves.append(region)
            return
        # tạo node con
        left_child = Region(left_bounds, left_indices, region.level + 1, region)
        right_child = Region(right_bounds, right_indices, region.level + 1, region)

        region.children = [left_child, right_child]

        # đệ quy tiếp
        self._split(left_child, X)
        self._split(right_child, X)
    def redistribute(self):
        """
        Data block concept: gom các leaf region liền kề vào cùng block
        để giới hạn pmax. Không dùng are_neighbors ở đây để tránh nhầm lẫn.
        """
        used = set()
        for r in self.leaves:
            if id(r) in used:
                continue
            block = [r]
            used.add(id(r))
            for r2 in self.leaves:
                if id(r2) in used:
                    continue
                if are_neighbors(r, r2):        
                    block.append(r2)
                    used.add(id(r2))
                if len(block) >= self.pmax:
                    break
            self.blocks.append(block)


def are_neighbors(r1, r2):
    """
    Normal Neighborhood:
    - 2 region là neighbor nếu chúng CHIA SẺ MỘT PHẦN BIÊN CHUNG
      trong ÍT NHẤT 1 chiều (tiếp xúc cạnh/mặt/siêu mặt phẳng).
    - Trong TẤT CẢ các chiều còn lại: chúng phải OVERLAP hoặc TOUCHING
      (không được tách rời).
    - Yêu cầu touching = True (tức là abs(a2-b1) < eps) ở ÍT NHẤT 1 DIM
      nhưng lại dùng `touching` như flag global → logic đúng hướng nhưng
      bỏ sót trường hợp overlap + touching ở khác dim.
    - Không kiểm tra nếu các dim khác bị TÁCH RỜI → neighbor sai.
    - Duyệt từng dim:
        + Nếu tách rời hoàn toàn (a2 < b1 hoặc b2 < a1) → không phải neighbor
        + Ghi nhận nếu có dim nào touching (chia sẻ đúng 1 điểm biên)
    - Cuối cùng: phải có ít nhất 1 dim touching → đây là "shared face"

    NOTE: overlap hoàn toàn (1 region nằm trong region kia) không phải neighbor
    theo normal neighborhood, nhưng refined_neighbors sẽ xử lý trường hợp đó.
    """
    touching_count = 0

    for (a1, a2), (b1, b2) in zip(r1.bounds, r2.bounds):
        # Tách rời hoàn toàn → chắc chắn không phải neighbor
        if a2 < b1 - 1e-9 or b2 < a1 - 1e-9:
            return False

        # Touching: chia sẻ đúng 1 điểm/cạnh biên
        if abs(a2 - b1) < 1e-9 or abs(b2 - a1) < 1e-9:
            touching_count += 1

    # Phải có ít nhất 1 chiều touching (shared boundary)
    return touching_count >= 1

def refined_neighbors(r1, r2):
    """
    Refined Neighborhood :
    - Dùng khi 2 region ở KHÁC LEVEL trong cây phân cấp
    - Kiểm tra overlap logic: max(a1,b1) <= min(a2,b2) ở tất cả chiều
    - Không áp dụng cho same region (r1 == r2)

    Thêm kiểm tra r1 is not r2 để tránh self-loop trong BFS
    """
    if r1 is r2:                  # tránh self-neighbor
        return False

    for (a1, a2), (b1, b2) in zip(r1.bounds, r2.bounds):
        if max(a1, b1) > min(a2, b2) + 1e-9:
            return False
    return True
def neighbor_degree(r1, r2):
    """
    Neighbor degree = số chiều có giao nhau thực sự (overlap > 0, không chỉ touching).
    dao động từ 0 (touching 1 điểm) đến k-1.
    Dùng để ưu tiên expand cluster theo neighbor có degree cao hơn.
    """
    degree = 0
    for (a1, a2), (b1, b2) in zip(r1.bounds, r2.bounds):
        overlap = min(a2, b2) - max(a1, b1)
        if overlap > 1e-9:
            degree += 1
    return degree
# BANG CLUSTERING
class BANGClustering:
    """
    1. Build BANG-Structure (GridDirectory + recursive split)
    2. Tính density cho mỗi leaf region
    3. Sort region theo density giảm dần
    4. BFS từ region dense nhất → mở rộng qua neighbor (are_neighbors)
    5. Cluster phải đạt min_cluster_size → gán label
    6. Region không đủ dense hoặc không liên thông → noise (-1)

    Params:
        pmax               : số điểm tối đa trong 1 region trước khi split
                             → ảnh hưởng trực tiếp đến kích thước leaf region
                             → pmax quá nhỏ (3): region 1-3 điểm, density biến thiên ít → BFS khó lan
                             → pmax=10-20 là hợp lý cho data kinh tế quốc gia
        max_depth          : độ sâu tối đa của cây split (6-10 là đủ)
        density_percentile : ngưỡng density (region dưới ngưỡng → noise candidate)
                             → 60-70 cho phép nhiều region vượt ngưỡng → nhiều cluster hơn
                             → TUNED cho Countries.csv: pmax=20, pct=65, min_cls=3 → k=6, sil=0.235
        min_cluster_size   : cluster có ít hơn số này → bị loại bỏ thành noise
        use_refined_neighbor: True → dùng refined_neighbors khi khác level 
     """ 
    def __init__(self, pmax=20, max_depth=8, density_percentile=65, min_cluster_size=3, use_refined_neighbor=True):
        self.pmax = pmax
        self.max_depth = max_depth
        self.density_percentile = density_percentile
        self.min_cluster_size = min_cluster_size
        self.use_refined_neighbor = use_refined_neighbor

    def _is_neighbor(self, ri, rj):
        if ri.level == rj.level:
            return are_neighbors(ri, rj)
        elif self.use_refined_neighbor:
            return refined_neighbors(ri, rj)
        else:
            return are_neighbors(ri, rj)

    def fit(self, X):
        X = np.asarray(X)

        # BƯỚC 1: Build BANG tree
        structure = BANGStructure(self.pmax, self.max_depth)
        structure.build(X)
        structure.redistribute()

        regions = structure.leaves   # chỉ lấy leaf regions
        densities = np.array([r.density() for r in regions])

        # BƯỚC 2: Tính density threshold
        if np.std(densities) < 1e-12:
            threshold = densities[0] * 0.9
        else:
            threshold = np.percentile(densities, self.density_percentile)
        # BƯỚC 3: Sort region theo density giảm dần
        order = np.argsort(densities)[::-1]
        labels = -np.ones(len(X), dtype=int)
        visited = set()
        cluster_id = 0
        # BƯỚC 4: BFS mở rộng cluster
        # duyệt từng region theo density
        for idx in order:
            # bỏ region đã duyệt
            if idx in visited:
                continue

            r = regions[idx]

            # bỏ vùng không đủ dense hoặc quá ít điểm
            if r.density() < threshold or len(r.indices) < self.min_cluster_size:
                visited.add(idx)
                continue

            queue = deque([idx])
            cluster_regions = []

            # BFS để expand cluster
            while queue:
                i = queue.popleft()

                if i in visited:
                    continue

                visited.add(i)
                ri = regions[i]
                cluster_regions.append(i)

                # BFS chỉ dùng are_neighbors (Normal Neighborhood)
                # cluster = tập region dense liên thông
                for j, rj in enumerate(regions):
                    if j not in visited and self._is_neighbor(ri, rj):
                        if rj.density() >= threshold:
                            queue.append(j)
            total_pts = sum(len(regions[ridx].indices) for ridx in cluster_regions)
            if total_pts < self.min_cluster_size:
                continue
 
            for ridx in cluster_regions:
                for p in regions[ridx].indices:
                    labels[p] = cluster_id
            cluster_id += 1
        self.labels_    = labels
        self.structure  = structure
        self.threshold_ = threshold
        self.densities_ = densities

        n_noise = int(np.sum(labels == -1))
        print(f"Clusters tìm được : {cluster_id}")
        print(f"Noise points       : {n_noise} ({n_noise/len(labels)*100:.1f}%)")
        print(f"Density threshold  : {threshold:.6f}")

        return self
# EVALUATION
def evaluate_clustering(X, labels):
    """
    Đánh giá chất lượng clustering với 3 metrics:
    - Silhouette     [-1, 1]  → càng gần 1 càng tốt
    - Davies-Bouldin [0, ∞)  → càng gần 0 càng tốt
    - Calinski-Harabasz [0, ∞) → càng cao càng tốt (thêm mới)

    Xử lý noise: chỉ evaluate trên các điểm KHÔNG phải noise (-1) -> đây là cách công bằng vì noise không thuộc cluster nào
    """
    labels = np.array(labels)
    unique = set(labels) - {-1}

    if len(unique) < 2:
        print("Không đủ cluster để evaluate (cần ≥ 2 cluster)")
        return

    mask        = labels >= 0
    X_eval      = X[mask]
    labels_eval = labels[mask]
    n_noise     = int(np.sum(~mask))
    noise_ratio = n_noise / len(labels) * 100
 
    sil = silhouette_score(X_eval, labels_eval)
    db  = davies_bouldin_score(X_eval, labels_eval)
    ch  = calinski_harabasz_score(X_eval, labels_eval)
 
    print(f"Số cluster           : {len(unique)}")
    print(f"Noise points         : {n_noise} ({noise_ratio:.1f}%)")
    print(f"Silhouette           : {sil:.4f}  (tốt hơn khi gần 1)")
    print(f"Davies-Bouldin       : {db:.4f}  (tốt hơn khi gần 0)")
    print(f"Calinski-Harabasz    : {ch:.2f}  (tốt hơn khi cao hơn)")
 
    return {"silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch,
            "noise_ratio": noise_ratio}

def plot_bang(X, model):
    """
    Vẽ kết quả BANG (PCA 2D).
    Sửa các vấn đề:
    1. Quá nhiều cluster → dùng tab20 + wrap màu
    2. Legend bị cắt → đặt ngoài axes
    3. Title hiển thị density_threshold để debug dễ hơn
    """
    if X.shape[1] != 2:
        print("Cần PCA 2D để visualize")
        return
 
    regions = model.structure.leaves
    labels  = model.labels_
 
    unique_labels = sorted(set(labels))
    n_cls         = len(set(labels) - {-1})
 
    fig, (ax, ax_table) = plt.subplots(
        1, 2, figsize=(14, 7),
        gridspec_kw={'width_ratios': [3, 1]}
    )
 
    # Vẽ grid (leaf regions)
    for r in regions:
        x1, x2 = r.bounds[0]
        y1, y2 = r.bounds[1]
        rect = plt.Rectangle(
            (x1, y1), x2 - x1, y2 - y1,
            fill=False, edgecolor='gray', alpha=0.2, linewidth=0.5
        )
        ax.add_patch(rect)
        
    cmap = plt.cm.get_cmap('tab20', max(n_cls, 1))
 
    for lb in unique_labels:
        idx = labels == lb
        if lb == -1:
            color      = 'lightgrey'
            label_name = 'Noise'
            size       = 15
            zorder     = 1
        else:
            #  Wrap màu để tránh IndexError khi n_cls > 20
            color      = cmap(lb % max(n_cls, 1))
            label_name = f'Cluster {lb}'
            size       = 25
            zorder     = 2
 
        ax.scatter(X[idx, 0], X[idx, 1],
                   c=[color], label=label_name, s=size, zorder=zorder, alpha=0.7)
 
    # Title đầy đủ để debug
    ax.set_title(
        f"BANG Clustering | k={n_cls} clusters | density_threshold={model.threshold_:.4f}",
        fontsize=10
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.grid(alpha=0.3)
 
    # Legend ngoài axes để không che data
    if n_cls <= 20:
        ax.legend(
            loc='upper left',
            bbox_to_anchor=(1.01, 1),
            borderaxespad=0,
            fontsize=7,
            markerscale=1.2
        )
 
    # Bảng thống kê
    from collections import Counter
    counter    = Counter(labels)
    table_data = []
    for k in sorted(counter):
        name    = "Noise" if k == -1 else f"Cluster {k}"
        count   = counter[k]
        percent = f"{count/len(labels)*100:.1f}%"
        table_data.append([name, count, percent])
 
    ax_table.axis('off')
    table = ax_table.table(
        cellText=table_data,
        colLabels=["Cluster", "Count", "%"],
        loc='center'
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.4)
    ax_table.set_title("Cluster Summary", fontsize=10)
 
    plt.tight_layout()
    plt.show()
 