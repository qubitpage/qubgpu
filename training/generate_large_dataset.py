"""
Large Dataset Generator for QubGPU Training
Generates 500MB+ of coding instruction/output pairs across multiple languages and frameworks.
"""

import json
import random
import hashlib
import os
import sys
import time
import itertools

OUTPUT_DIR = "/opt/qubgpu/datasets"
TARGET_SIZE_MB = 600  # ~600MB JSONL

# ──────────────────────────────────────────────────────────────────
# TEMPLATES — Each returns (instruction, output) pairs
# ──────────────────────────────────────────────────────────────────

# ── PHP / Laravel ──────────────────────────────────────────────

PHP_MODELS = [
    "User", "Product", "Order", "Category", "Invoice", "Payment",
    "Customer", "Subscription", "Cart", "CartItem", "Review", "Comment",
    "Post", "Tag", "Media", "Notification", "Setting", "Role", "Permission",
    "Address", "Shipping", "Coupon", "Wishlist", "Brand", "Variant",
    "Attribute", "AttributeValue", "Page", "Menu", "MenuItem", "Portfolio",
    "Testimonial", "FAQ", "Contact", "Newsletter", "Campaign", "Template",
    "Warehouse", "StockMovement", "Supplier", "PurchaseOrder", "Return",
    "Refund", "Tax", "Currency", "Language", "Translation", "Audit",
    "Session", "ApiKey", "Webhook", "Log", "Export", "Import", "Report",
]

PHP_FIELDS = {
    "User": ["name", "email", "password", "role", "avatar", "phone", "is_active", "email_verified_at"],
    "Product": ["name", "slug", "description", "price", "compare_price", "sku", "stock", "weight", "is_active", "category_id", "brand_id"],
    "Order": ["user_id", "order_number", "status", "subtotal", "tax", "shipping_cost", "total", "payment_method", "shipping_address_id", "notes"],
    "Category": ["name", "slug", "description", "parent_id", "image", "sort_order", "is_active"],
    "Invoice": ["order_id", "invoice_number", "amount", "tax_amount", "total", "status", "due_date", "paid_at"],
    "Payment": ["order_id", "amount", "currency", "method", "transaction_id", "status", "gateway_response"],
    "Customer": ["first_name", "last_name", "email", "phone", "company", "tax_id", "notes"],
    "Cart": ["user_id", "session_id", "subtotal", "tax", "total", "coupon_id"],
    "Review": ["product_id", "user_id", "rating", "title", "body", "is_approved"],
    "Post": ["title", "slug", "body", "excerpt", "featured_image", "author_id", "published_at", "status"],
    "Subscription": ["user_id", "plan_id", "status", "starts_at", "ends_at", "trial_ends_at", "stripe_id"],
    "Notification": ["user_id", "type", "title", "message", "data", "read_at"],
    "Address": ["user_id", "type", "first_name", "last_name", "street", "city", "state", "zip", "country", "phone"],
    "Coupon": ["code", "type", "value", "min_order", "max_uses", "used_count", "starts_at", "expires_at"],
    "Warehouse": ["name", "code", "address", "city", "country", "is_active", "priority"],
}

PHP_RELATIONSHIPS = ["hasMany", "belongsTo", "belongsToMany", "hasOne", "morphMany", "morphTo", "hasManyThrough"]
PHP_SCOPES = ["active", "inactive", "recent", "popular", "featured", "published", "draft", "pending", "approved", "rejected", "expired", "byUser", "byCategory", "byStatus", "byDateRange", "search", "withDiscount", "inStock", "outOfStock", "priceRange"]
PHP_METHODS = ["create", "update", "delete", "find", "search", "filter", "sort", "paginate", "export", "import", "archive", "restore", "duplicate", "merge", "validate", "process", "calculate", "generate", "notify", "sync", "attach", "detach", "toggle"]

def gen_php_model():
    model = random.choice(PHP_MODELS)
    fields = PHP_FIELDS.get(model, ["name", "slug", "description", "status", "is_active", "created_at"])
    relations = random.sample(PHP_MODELS, min(random.randint(1, 4), len(PHP_MODELS)))
    rel_types = [random.choice(PHP_RELATIONSHIPS) for _ in relations]

    scopes = random.sample(PHP_SCOPES, random.randint(2, 5))
    casts = []
    for f in fields:
        if "is_" in f:
            casts.append(f"        '{f}' => 'boolean',")
        elif "_at" in f:
            casts.append(f"        '{f}' => 'datetime',")
        elif f in ("price", "total", "amount", "subtotal", "tax", "shipping_cost", "compare_price", "value", "min_order", "weight"):
            casts.append(f"        '{f}' => 'decimal:2',")
        elif f in ("data", "gateway_response", "meta"):
            casts.append(f"        '{f}' => 'array',")

    instruction = f"Create a complete Laravel Eloquent model for {model} with all relationships, scopes, casts, and accessors."

    lines = [
        f"<?php\n\nnamespace App\\Models;\n",
        f"use Illuminate\\Database\\Eloquent\\Factories\\HasFactory;",
        f"use Illuminate\\Database\\Eloquent\\Model;",
        f"use Illuminate\\Database\\Eloquent\\SoftDeletes;\n",
        f"class {model} extends Model",
        f"{{",
        f"    use HasFactory, SoftDeletes;\n",
        f"    protected $fillable = [",
    ]
    for f in fields:
        lines.append(f"        '{f}',")
    lines.append(f"    ];\n")

    if casts:
        lines.append(f"    protected $casts = [")
        lines.extend(casts)
        lines.append(f"    ];\n")

    for rel, rtype in zip(relations, rel_types):
        if rtype == "belongsTo":
            fk = rel.lower() + "_id"
            lines.append(f"    public function {rel.lower()}()")
            lines.append(f"    {{")
            lines.append(f"        return $this->{rtype}({rel}::class, '{fk}');")
            lines.append(f"    }}\n")
        elif rtype == "belongsToMany":
            lines.append(f"    public function {rel.lower()}s()")
            lines.append(f"    {{")
            pivot = '_'.join(sorted([model.lower(), rel.lower()]))
            lines.append(f"        return $this->{rtype}({rel}::class, '{pivot}')->withTimestamps();")
            lines.append(f"    }}\n")
        else:
            lines.append(f"    public function {rel.lower()}s()")
            lines.append(f"    {{")
            lines.append(f"        return $this->{rtype}({rel}::class);")
            lines.append(f"    }}\n")

    for scope in scopes:
        if scope == "search":
            lines.append(f"    public function scopeSearch($query, string $term)")
            lines.append(f"    {{")
            search_fields = [f for f in fields if f in ("name", "title", "description", "email", "slug", "body", "code")]
            if not search_fields:
                search_fields = [fields[0]]
            where_clauses = [f"->orWhere('{sf}', 'LIKE', \"%$term%\")" for sf in search_fields]
            lines.append(f"        return $query->where(function ($q) use ($term) {{")
            lines.append(f"            $q->where('{search_fields[0]}', 'LIKE', \"%$term%\")")
            for wc in where_clauses[1:]:
                lines.append(f"              {wc}")
            lines.append(f"        ;}});")
            lines.append(f"    }}\n")
        elif scope == "byDateRange":
            lines.append(f"    public function scopeByDateRange($query, $from, $to)")
            lines.append(f"    {{")
            lines.append(f"        return $query->whereBetween('created_at', [$from, $to]);")
            lines.append(f"    }}\n")
        elif scope == "priceRange":
            lines.append(f"    public function scopePriceRange($query, float $min, float $max)")
            lines.append(f"    {{")
            lines.append(f"        return $query->whereBetween('price', [$min, $max]);")
            lines.append(f"    }}\n")
        elif scope == "byUser":
            lines.append(f"    public function scopeByUser($query, int $userId)")
            lines.append(f"    {{")
            lines.append(f"        return $query->where('user_id', $userId);")
            lines.append(f"    }}\n")
        elif scope == "byCategory":
            lines.append(f"    public function scopeByCategory($query, int $categoryId)")
            lines.append(f"    {{")
            lines.append(f"        return $query->where('category_id', $categoryId);")
            lines.append(f"    }}\n")
        elif scope == "byStatus":
            lines.append(f"    public function scopeByStatus($query, string $status)")
            lines.append(f"    {{")
            lines.append(f"        return $query->where('status', $status);")
            lines.append(f"    }}\n")
        else:
            lines.append(f"    public function scope{scope.title()}($query)")
            lines.append(f"    {{")
            if scope in ("active", "published", "approved", "featured"):
                lines.append(f"        return $query->where('{scope if scope != 'active' else 'is_active'}', true);")
            elif scope in ("inactive", "draft", "rejected"):
                col = 'is_active' if scope == 'inactive' else 'status'
                val = 'false' if scope == 'inactive' else "'" + scope + "'"
                lines.append(f"        return $query->where('{col}', {val});")
            elif scope == "recent":
                lines.append(f"        return $query->orderByDesc('created_at');")
            elif scope == "popular":
                lines.append(f"        return $query->orderByDesc('views_count');")
            elif scope == "pending":
                lines.append(f"        return $query->where('status', 'pending');")
            elif scope == "expired":
                lines.append(f"        return $query->where('expires_at', '<', now());")
            elif scope == "inStock":
                lines.append(f"        return $query->where('stock', '>', 0);")
            elif scope == "outOfStock":
                lines.append(f"        return $query->where('stock', '<=', 0);")
            elif scope == "withDiscount":
                lines.append(f"        return $query->whereNotNull('compare_price')->whereColumn('compare_price', '>', 'price');")
            lines.append(f"    }}\n")

    lines.append("}")

    return instruction, "\n".join(lines)


def gen_php_controller():
    model = random.choice(PHP_MODELS)
    fields = PHP_FIELDS.get(model, ["name", "slug", "description", "status", "is_active"])

    instruction = f"Write a complete Laravel REST API controller for {model} with index, store, show, update, destroy, and search."

    rules = {}
    for f in fields:
        if f.endswith("_id"):
            rules[f] = "'required|integer|exists:" + f.replace("_id", "s") + ",id'"
        elif f == "email":
            rules[f] = "'required|email|unique:" + model.lower() + "s,email'"
        elif f == "password":
            rules[f] = "'required|string|min:8|confirmed'"
        elif f == "slug":
            rules[f] = "'required|string|unique:" + model.lower() + "s,slug'"
        elif f in ("price", "total", "amount", "subtotal", "tax", "weight", "value", "min_order"):
            rules[f] = "'required|numeric|min:0'"
        elif f in ("stock",):
            rules[f] = "'required|integer|min:0'"
        elif f.startswith("is_"):
            rules[f] = "'boolean'"
        elif f.endswith("_at"):
            rules[f] = "'nullable|date'"
        else:
            rules[f] = "'required|string|max:255'"

    rule_lines = ",\n            ".join(f"'{k}' => {v}" for k, v in rules.items())

    code = f"""<?php

namespace App\\Http\\Controllers\\Api;

use App\\Http\\Controllers\\Controller;
use App\\Models\\{model};
use Illuminate\\Http\\Request;
use Illuminate\\Http\\JsonResponse;

class {model}Controller extends Controller
{{
    public function index(Request $request): JsonResponse
    {{
        $query = {model}::query();

        if ($request->has('search')) {{
            $query->search($request->search);
        }}

        if ($request->has('status')) {{
            $query->byStatus($request->status);
        }}

        if ($request->has('sort')) {{
            $direction = $request->get('direction', 'asc');
            $query->orderBy($request->sort, $direction);
        }} else {{
            $query->latest();
        }}

        ${model.lower()}s = $query->paginate($request->get('per_page', 15));

        return response()->json(${model.lower()}s);
    }}

    public function store(Request $request): JsonResponse
    {{
        $validated = $request->validate([
            {rule_lines}
        ]);

        ${model.lower()} = {model}::create($validated);

        return response()->json([
            'message' => '{model} created successfully',
            'data' => ${model.lower()},
        ], 201);
    }}

    public function show({model} ${model.lower()}): JsonResponse
    {{
        ${model.lower()}->load(['{random.choice(PHP_MODELS).lower()}s']);

        return response()->json(${model.lower()});
    }}

    public function update(Request $request, {model} ${model.lower()}): JsonResponse
    {{
        $validated = $request->validate([
            {rule_lines.replace("'required|", "'sometimes|required|")}
        ]);

        ${model.lower()}->update($validated);

        return response()->json([
            'message' => '{model} updated successfully',
            'data' => ${model.lower()}->fresh(),
        ]);
    }}

    public function destroy({model} ${model.lower()}): JsonResponse
    {{
        ${model.lower()}->delete();

        return response()->json([
            'message' => '{model} deleted successfully',
        ]);
    }}
}}"""

    return instruction, code


def gen_php_migration():
    model = random.choice(PHP_MODELS)
    table = model.lower() + "s"
    fields = PHP_FIELDS.get(model, ["name", "description", "status", "is_active"])

    instruction = f"Create a Laravel migration for the {table} table with proper column types, indexes, and foreign keys."

    col_lines = []
    for f in fields:
        if f == "email":
            col_lines.append(f"            $table->string('{f}')->unique();")
        elif f == "slug":
            col_lines.append(f"            $table->string('{f}')->unique();")
        elif f == "password":
            col_lines.append(f"            $table->string('{f}');")
        elif f.endswith("_id"):
            ref_table = f.replace("_id", "s")
            col_lines.append(f"            $table->foreignId('{f}')->constrained('{ref_table}')->cascadeOnDelete();")
        elif f.startswith("is_"):
            col_lines.append(f"            $table->boolean('{f}')->default(false);")
        elif f in ("price", "total", "amount", "subtotal", "tax", "shipping_cost", "compare_price", "value", "min_order", "weight"):
            col_lines.append(f"            $table->decimal('{f}', 10, 2)->default(0);")
        elif f in ("stock", "sort_order", "priority", "rating", "used_count", "max_uses", "views_count"):
            col_lines.append(f"            $table->integer('{f}')->default(0);")
        elif f.endswith("_at"):
            col_lines.append(f"            $table->timestamp('{f}')->nullable();")
        elif f in ("description", "body", "notes", "excerpt", "gateway_response", "data"):
            col_lines.append(f"            $table->text('{f}')->nullable();")
        elif f in ("image", "avatar", "featured_image"):
            col_lines.append(f"            $table->string('{f}')->nullable();")
        elif f == "status":
            col_lines.append(f"            $table->enum('{f}', ['active', 'inactive', 'pending', 'completed', 'cancelled'])->default('active');")
        elif f == "type":
            col_lines.append(f"            $table->string('{f}')->default('default');")
        elif f in ("phone",):
            col_lines.append(f"            $table->string('{f}', 20)->nullable();")
        else:
            col_lines.append(f"            $table->string('{f}');")

    cols = "\n".join(col_lines)

    code = f"""<?php

use Illuminate\\Database\\Migrations\\Migration;
use Illuminate\\Database\\Schema\\Blueprint;
use Illuminate\\Support\\Facades\\Schema;

return new class extends Migration
{{
    public function up(): void
    {{
        Schema::create('{table}', function (Blueprint $table) {{
            $table->id();
{cols}
            $table->timestamps();
            $table->softDeletes();

            $table->index('created_at');
            $table->index('status');
        }});
    }}

    public function down(): void
    {{
        Schema::dropIfExists('{table}');
    }}
}};"""

    return instruction, code


# ── Python ────────────────────────────────────────────────────────

PYTHON_TOPICS = [
    ("binary search", "def binary_search(arr: list[int], target: int) -> int:\n    left, right = 0, len(arr) - 1\n    while left <= right:\n        mid = (left + right) // 2\n        if arr[mid] == target:\n            return mid\n        elif arr[mid] < target:\n            left = mid + 1\n        else:\n            right = mid - 1\n    return -1"),
    ("merge sort", "def merge_sort(arr: list) -> list:\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    return merge(left, right)\n\ndef merge(left: list, right: list) -> list:\n    result = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            result.append(left[i])\n            i += 1\n        else:\n            result.append(right[j])\n            j += 1\n    result.extend(left[i:])\n    result.extend(right[j:])\n    return result"),
    ("linked list", "class ListNode:\n    def __init__(self, val=0, next=None):\n        self.val = val\n        self.next = next\n\nclass LinkedList:\n    def __init__(self):\n        self.head = None\n\n    def append(self, val):\n        node = ListNode(val)\n        if not self.head:\n            self.head = node\n            return\n        curr = self.head\n        while curr.next:\n            curr = curr.next\n        curr.next = node\n\n    def delete(self, val):\n        if not self.head:\n            return\n        if self.head.val == val:\n            self.head = self.head.next\n            return\n        curr = self.head\n        while curr.next and curr.next.val != val:\n            curr = curr.next\n        if curr.next:\n            curr.next = curr.next.next\n\n    def reverse(self):\n        prev = None\n        curr = self.head\n        while curr:\n            nxt = curr.next\n            curr.next = prev\n            prev = curr\n            curr = nxt\n        self.head = prev\n\n    def to_list(self) -> list:\n        result = []\n        curr = self.head\n        while curr:\n            result.append(curr.val)\n            curr = curr.next\n        return result"),
    ("hash map", "class HashMap:\n    def __init__(self, capacity=16):\n        self.capacity = capacity\n        self.size = 0\n        self.buckets = [[] for _ in range(capacity)]\n        self.load_factor = 0.75\n\n    def _hash(self, key) -> int:\n        return hash(key) % self.capacity\n\n    def put(self, key, value):\n        idx = self._hash(key)\n        for i, (k, v) in enumerate(self.buckets[idx]):\n            if k == key:\n                self.buckets[idx][i] = (key, value)\n                return\n        self.buckets[idx].append((key, value))\n        self.size += 1\n        if self.size / self.capacity > self.load_factor:\n            self._resize()\n\n    def get(self, key, default=None):\n        idx = self._hash(key)\n        for k, v in self.buckets[idx]:\n            if k == key:\n                return v\n        return default\n\n    def delete(self, key) -> bool:\n        idx = self._hash(key)\n        for i, (k, v) in enumerate(self.buckets[idx]):\n            if k == key:\n                self.buckets[idx].pop(i)\n                self.size -= 1\n                return True\n        return False\n\n    def _resize(self):\n        old = self.buckets\n        self.capacity *= 2\n        self.buckets = [[] for _ in range(self.capacity)]\n        self.size = 0\n        for bucket in old:\n            for k, v in bucket:\n                self.put(k, v)"),
    ("LRU cache", "from collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n        self.cache = OrderedDict()\n\n    def get(self, key: int) -> int:\n        if key not in self.cache:\n            return -1\n        self.cache.move_to_end(key)\n        return self.cache[key]\n\n    def put(self, key: int, value: int) -> None:\n        if key in self.cache:\n            self.cache.move_to_end(key)\n        self.cache[key] = value\n        if len(self.cache) > self.capacity:\n            self.cache.popitem(last=False)"),
    ("graph BFS", "from collections import deque\n\ndef bfs(graph: dict[int, list[int]], start: int) -> list[int]:\n    visited = set()\n    queue = deque([start])\n    visited.add(start)\n    order = []\n    while queue:\n        node = queue.popleft()\n        order.append(node)\n        for neighbor in graph.get(node, []):\n            if neighbor not in visited:\n                visited.add(neighbor)\n                queue.append(neighbor)\n    return order\n\ndef shortest_path(graph: dict, start: int, end: int) -> list[int]:\n    queue = deque([(start, [start])])\n    visited = {start}\n    while queue:\n        node, path = queue.popleft()\n        if node == end:\n            return path\n        for neighbor in graph.get(node, []):\n            if neighbor not in visited:\n                visited.add(neighbor)\n                queue.append((neighbor, path + [neighbor]))\n    return []"),
    ("binary tree", "class TreeNode:\n    def __init__(self, val=0, left=None, right=None):\n        self.val = val\n        self.left = left\n        self.right = right\n\nclass BST:\n    def __init__(self):\n        self.root = None\n\n    def insert(self, val):\n        self.root = self._insert(self.root, val)\n\n    def _insert(self, node, val):\n        if not node:\n            return TreeNode(val)\n        if val < node.val:\n            node.left = self._insert(node.left, val)\n        elif val > node.val:\n            node.right = self._insert(node.right, val)\n        return node\n\n    def search(self, val) -> bool:\n        return self._search(self.root, val)\n\n    def _search(self, node, val) -> bool:\n        if not node:\n            return False\n        if val == node.val:\n            return True\n        if val < node.val:\n            return self._search(node.left, val)\n        return self._search(node.right, val)\n\n    def inorder(self) -> list:\n        result = []\n        self._inorder(self.root, result)\n        return result\n\n    def _inorder(self, node, result):\n        if node:\n            self._inorder(node.left, result)\n            result.append(node.val)\n            self._inorder(node.right, result)"),
    ("decorator pattern", "import functools\nimport time\nimport logging\n\ndef timer(func):\n    @functools.wraps(func)\n    def wrapper(*args, **kwargs):\n        start = time.perf_counter()\n        result = func(*args, **kwargs)\n        elapsed = time.perf_counter() - start\n        logging.info(f'{func.__name__} took {elapsed:.4f}s')\n        return result\n    return wrapper\n\ndef retry(max_attempts=3, delay=1.0, exceptions=(Exception,)):\n    def decorator(func):\n        @functools.wraps(func)\n        def wrapper(*args, **kwargs):\n            for attempt in range(1, max_attempts + 1):\n                try:\n                    return func(*args, **kwargs)\n                except exceptions as e:\n                    if attempt == max_attempts:\n                        raise\n                    logging.warning(f'{func.__name__} attempt {attempt} failed: {e}')\n                    time.sleep(delay * attempt)\n        return wrapper\n    return decorator\n\ndef cache(maxsize=128):\n    def decorator(func):\n        _cache = {}\n        @functools.wraps(func)\n        def wrapper(*args):\n            if args in _cache:\n                return _cache[args]\n            result = func(*args)\n            if len(_cache) >= maxsize:\n                _cache.pop(next(iter(_cache)))\n            _cache[args] = result\n            return result\n        return wrapper\n    return decorator"),
]

PYTHON_ASYNC = [
    ("async HTTP client", "import aiohttp\nimport asyncio\nfrom dataclasses import dataclass\n\n@dataclass\nclass APIResponse:\n    status: int\n    data: dict\n    headers: dict\n\nclass AsyncHTTPClient:\n    def __init__(self, base_url: str, timeout: int = 30):\n        self.base_url = base_url.rstrip('/')\n        self.timeout = aiohttp.ClientTimeout(total=timeout)\n        self._session = None\n\n    async def __aenter__(self):\n        self._session = aiohttp.ClientSession(timeout=self.timeout)\n        return self\n\n    async def __aexit__(self, *args):\n        if self._session:\n            await self._session.close()\n\n    async def get(self, path: str, params: dict = None) -> APIResponse:\n        url = f'{self.base_url}/{path.lstrip(\"/\")}'\n        async with self._session.get(url, params=params) as resp:\n            data = await resp.json()\n            return APIResponse(resp.status, data, dict(resp.headers))\n\n    async def post(self, path: str, json: dict = None) -> APIResponse:\n        url = f'{self.base_url}/{path.lstrip(\"/\")}'\n        async with self._session.post(url, json=json) as resp:\n            data = await resp.json()\n            return APIResponse(resp.status, data, dict(resp.headers))\n\n    async def batch_get(self, paths: list[str], concurrency: int = 10) -> list[APIResponse]:\n        semaphore = asyncio.Semaphore(concurrency)\n        async def fetch(path):\n            async with semaphore:\n                return await self.get(path)\n        return await asyncio.gather(*[fetch(p) for p in paths])"),
    ("async task queue", "import asyncio\nfrom typing import Callable, Any\nfrom dataclasses import dataclass, field\nfrom datetime import datetime\n\n@dataclass\nclass Task:\n    id: str\n    func: Callable\n    args: tuple = ()\n    kwargs: dict = field(default_factory=dict)\n    priority: int = 0\n    created_at: datetime = field(default_factory=datetime.now)\n    result: Any = None\n    error: str = None\n    status: str = 'pending'\n\nclass AsyncTaskQueue:\n    def __init__(self, workers: int = 4):\n        self.workers = workers\n        self._queue = asyncio.PriorityQueue()\n        self._results = {}\n        self._running = False\n\n    async def submit(self, task: Task):\n        await self._queue.put((-task.priority, task.id, task))\n\n    async def _worker(self, worker_id: int):\n        while self._running:\n            try:\n                _, task_id, task = await asyncio.wait_for(self._queue.get(), timeout=1.0)\n                task.status = 'running'\n                try:\n                    if asyncio.iscoroutinefunction(task.func):\n                        task.result = await task.func(*task.args, **task.kwargs)\n                    else:\n                        task.result = task.func(*task.args, **task.kwargs)\n                    task.status = 'completed'\n                except Exception as e:\n                    task.error = str(e)\n                    task.status = 'failed'\n                self._results[task_id] = task\n                self._queue.task_done()\n            except asyncio.TimeoutError:\n                continue\n\n    async def start(self):\n        self._running = True\n        workers = [asyncio.create_task(self._worker(i)) for i in range(self.workers)]\n        return workers\n\n    async def stop(self):\n        self._running = False\n        await self._queue.join()\n\n    def get_result(self, task_id: str) -> Task:\n        return self._results.get(task_id)"),
    ("async database pool", "import asyncio\nfrom typing import Any\nfrom contextlib import asynccontextmanager\n\nclass AsyncDBPool:\n    def __init__(self, dsn: str, min_size: int = 5, max_size: int = 20):\n        self.dsn = dsn\n        self.min_size = min_size\n        self.max_size = max_size\n        self._pool = asyncio.Queue(maxsize=max_size)\n        self._size = 0\n        self._lock = asyncio.Lock()\n\n    async def initialize(self):\n        for _ in range(self.min_size):\n            conn = await self._create_connection()\n            await self._pool.put(conn)\n\n    async def _create_connection(self):\n        self._size += 1\n        return {'dsn': self.dsn, 'id': self._size, 'in_use': False}\n\n    @asynccontextmanager\n    async def acquire(self):\n        conn = None\n        try:\n            try:\n                conn = self._pool.get_nowait()\n            except asyncio.QueueEmpty:\n                async with self._lock:\n                    if self._size < self.max_size:\n                        conn = await self._create_connection()\n                    else:\n                        conn = await self._pool.get()\n            conn['in_use'] = True\n            yield conn\n        finally:\n            if conn:\n                conn['in_use'] = False\n                await self._pool.put(conn)\n\n    async def execute(self, query: str, params: tuple = ()) -> list[dict]:\n        async with self.acquire() as conn:\n            await asyncio.sleep(0.001)\n            return [{'query': query, 'params': params, 'conn': conn['id']}]\n\n    async def close(self):\n        while not self._pool.empty():\n            await self._pool.get()"),
]

PYTHON_DATA_STRUCTURES = [
    ("trie", "class TrieNode:\n    def __init__(self):\n        self.children = {}\n        self.is_end = False\n        self.count = 0\n\nclass Trie:\n    def __init__(self):\n        self.root = TrieNode()\n\n    def insert(self, word: str) -> None:\n        node = self.root\n        for char in word:\n            if char not in node.children:\n                node.children[char] = TrieNode()\n            node = node.children[char]\n        node.is_end = True\n        node.count += 1\n\n    def search(self, word: str) -> bool:\n        node = self._find(word)\n        return node is not None and node.is_end\n\n    def starts_with(self, prefix: str) -> bool:\n        return self._find(prefix) is not None\n\n    def _find(self, prefix: str) -> TrieNode:\n        node = self.root\n        for char in prefix:\n            if char not in node.children:\n                return None\n            node = node.children[char]\n        return node\n\n    def autocomplete(self, prefix: str, limit: int = 10) -> list[str]:\n        node = self._find(prefix)\n        if not node:\n            return []\n        results = []\n        self._dfs(node, prefix, results, limit)\n        return results\n\n    def _dfs(self, node: TrieNode, path: str, results: list, limit: int):\n        if len(results) >= limit:\n            return\n        if node.is_end:\n            results.append(path)\n        for char, child in sorted(node.children.items()):\n            self._dfs(child, path + char, results, limit)"),
    ("heap", "class MinHeap:\n    def __init__(self):\n        self.heap = []\n\n    def parent(self, i: int) -> int:\n        return (i - 1) // 2\n\n    def left(self, i: int) -> int:\n        return 2 * i + 1\n\n    def right(self, i: int) -> int:\n        return 2 * i + 2\n\n    def push(self, val) -> None:\n        self.heap.append(val)\n        self._sift_up(len(self.heap) - 1)\n\n    def pop(self):\n        if not self.heap:\n            raise IndexError('pop from empty heap')\n        self._swap(0, len(self.heap) - 1)\n        val = self.heap.pop()\n        if self.heap:\n            self._sift_down(0)\n        return val\n\n    def peek(self):\n        if not self.heap:\n            raise IndexError('peek from empty heap')\n        return self.heap[0]\n\n    def _sift_up(self, i: int):\n        while i > 0 and self.heap[i] < self.heap[self.parent(i)]:\n            self._swap(i, self.parent(i))\n            i = self.parent(i)\n\n    def _sift_down(self, i: int):\n        size = len(self.heap)\n        while True:\n            smallest = i\n            l, r = self.left(i), self.right(i)\n            if l < size and self.heap[l] < self.heap[smallest]:\n                smallest = l\n            if r < size and self.heap[r] < self.heap[smallest]:\n                smallest = r\n            if smallest == i:\n                break\n            self._swap(i, smallest)\n            i = smallest\n\n    def _swap(self, i: int, j: int):\n        self.heap[i], self.heap[j] = self.heap[j], self.heap[i]\n\n    def __len__(self) -> int:\n        return len(self.heap)"),
    ("disjoint set", "class DisjointSet:\n    def __init__(self, n: int):\n        self.parent = list(range(n))\n        self.rank = [0] * n\n        self.size = [1] * n\n        self.components = n\n\n    def find(self, x: int) -> int:\n        if self.parent[x] != x:\n            self.parent[x] = self.find(self.parent[x])\n        return self.parent[x]\n\n    def union(self, x: int, y: int) -> bool:\n        rx, ry = self.find(x), self.find(y)\n        if rx == ry:\n            return False\n        if self.rank[rx] < self.rank[ry]:\n            rx, ry = ry, rx\n        self.parent[ry] = rx\n        self.size[rx] += self.size[ry]\n        if self.rank[rx] == self.rank[ry]:\n            self.rank[rx] += 1\n        self.components -= 1\n        return True\n\n    def connected(self, x: int, y: int) -> bool:\n        return self.find(x) == self.find(y)\n\n    def component_size(self, x: int) -> int:\n        return self.size[self.find(x)]"),
]


# ── JavaScript / TypeScript / React / Next.js ──────────────────

JS_COMPONENTS = [
    "Button", "Modal", "Dropdown", "Table", "Form", "Input", "Select",
    "Textarea", "Checkbox", "Radio", "Switch", "Tabs", "Accordion",
    "Toast", "Alert", "Badge", "Card", "Avatar", "Tooltip", "Popover",
    "Pagination", "Breadcrumb", "Navbar", "Sidebar", "Footer", "Header",
    "SearchBar", "FileUpload", "ImageGallery", "DataGrid", "Calendar",
    "DatePicker", "TimePicker", "RichTextEditor", "ColorPicker", "Slider",
    "ProgressBar", "Spinner", "Skeleton", "Stepper", "TreeView", "Chart",
]

def gen_react_component():
    comp = random.choice(JS_COMPONENTS)
    props = random.sample(["variant", "size", "disabled", "loading", "error", "className", "onClick", "onChange", "children", "label", "placeholder", "value", "defaultValue", "icon", "color", "fullWidth"], random.randint(3, 7))

    instruction = f"Create a TypeScript React component for {comp} with proper props interface, variants, and accessibility."

    prop_defs = []
    for p in props:
        if p == "variant":
            prop_defs.append(f"  variant?: 'primary' | 'secondary' | 'danger' | 'ghost';")
        elif p == "size":
            prop_defs.append(f"  size?: 'sm' | 'md' | 'lg';")
        elif p in ("disabled", "loading", "fullWidth"):
            prop_defs.append(f"  {p}?: boolean;")
        elif p in ("onClick", "onChange"):
            prop_defs.append(f"  {p}?: (e: React.{'MouseEvent' if p=='onClick' else 'ChangeEvent'}<HTMLElement>) => void;")
        elif p == "children":
            prop_defs.append(f"  {p}?: React.ReactNode;")
        elif p == "icon":
            prop_defs.append(f"  {p}?: React.ReactNode;")
        elif p == "color":
            prop_defs.append(f"  {p}?: string;")
        else:
            prop_defs.append(f"  {p}?: string;")

    props_str = "\n".join(prop_defs)

    code = f"""import React, {{ forwardRef }} from 'react';
import clsx from 'clsx';

interface {comp}Props {{
{props_str}
}}

const variantStyles = {{
  primary: 'bg-blue-600 text-white hover:bg-blue-700 border-blue-600',
  secondary: 'bg-gray-200 text-gray-800 hover:bg-gray-300 border-gray-300',
  danger: 'bg-red-600 text-white hover:bg-red-700 border-red-600',
  ghost: 'bg-transparent text-gray-700 hover:bg-gray-100 border-transparent',
}};

const sizeStyles = {{
  sm: 'px-3 py-1.5 text-sm',
  md: 'px-4 py-2 text-base',
  lg: 'px-6 py-3 text-lg',
}};

export const {comp} = forwardRef<HTMLDivElement, {comp}Props>(
  ({{ variant = 'primary', size = 'md', disabled = false, loading = false, className, children, ...rest }}, ref) => {{
    return (
      <div
        ref={{ref}}
        className={{clsx(
          'inline-flex items-center justify-center rounded-md border font-medium transition-colors',
          'focus:outline-none focus:ring-2 focus:ring-offset-2 focus:ring-blue-500',
          variantStyles[variant],
          sizeStyles[size],
          disabled && 'opacity-50 cursor-not-allowed pointer-events-none',
          loading && 'relative',
          className,
        )}}
        role="{comp.lower()}"
        aria-disabled={{disabled || loading}}
        {{...rest}}
      >
        {{loading && (
          <svg className="animate-spin -ml-1 mr-2 h-4 w-4" viewBox="0 0 24 24">
            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" fill="none" />
            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z" />
          </svg>
        )}}
        {{children}}
      </div>
    );
  }}
);

{comp}.displayName = '{comp}';
export default {comp};"""

    return instruction, code


def gen_nextjs_api():
    resource = random.choice(["users", "products", "orders", "categories", "posts", "comments", "reviews", "auth", "payments", "subscriptions", "notifications", "settings", "uploads"])

    instruction = f"Write a Next.js 14 App Router API route handler for /{resource} with GET, POST, PUT, DELETE methods and proper error handling."

    code = f"""import {{ NextRequest, NextResponse }} from 'next/server';
import {{ z }} from 'zod';

const {resource}Schema = z.object({{
  name: z.string().min(1).max(255),
  {'email: z.string().email(),' if resource in ('users', 'auth') else ''}
  description: z.string().optional(),
  status: z.enum(['active', 'inactive', 'pending']).default('active'),
}});

// GET /{resource}
export async function GET(request: NextRequest) {{
  try {{
    const {{ searchParams }} = new URL(request.url);
    const page = parseInt(searchParams.get('page') || '1');
    const limit = parseInt(searchParams.get('limit') || '10');
    const search = searchParams.get('search') || '';

    // In production, replace with actual database query
    const offset = (page - 1) * limit;

    return NextResponse.json({{
      data: [],
      pagination: {{
        page,
        limit,
        total: 0,
        totalPages: 0,
      }},
    }});
  }} catch (error) {{
    console.error('GET /{resource} error:', error);
    return NextResponse.json(
      {{ error: 'Internal server error' }},
      {{ status: 500 }}
    );
  }}
}}

// POST /{resource}
export async function POST(request: NextRequest) {{
  try {{
    const body = await request.json();
    const validated = {resource}Schema.parse(body);

    // In production, insert into database
    const created = {{
      id: crypto.randomUUID(),
      ...validated,
      createdAt: new Date().toISOString(),
    }};

    return NextResponse.json({{ data: created }}, {{ status: 201 }});
  }} catch (error) {{
    if (error instanceof z.ZodError) {{
      return NextResponse.json(
        {{ error: 'Validation failed', details: error.errors }},
        {{ status: 422 }}
      );
    }}
    console.error('POST /{resource} error:', error);
    return NextResponse.json(
      {{ error: 'Internal server error' }},
      {{ status: 500 }}
    );
  }}
}}

// PUT /{resource}/[id]
export async function PUT(request: NextRequest) {{
  try {{
    const body = await request.json();
    const validated = {resource}Schema.partial().parse(body);
    const id = request.nextUrl.searchParams.get('id');

    if (!id) {{
      return NextResponse.json({{ error: 'ID required' }}, {{ status: 400 }});
    }}

    const updated = {{
      id,
      ...validated,
      updatedAt: new Date().toISOString(),
    }};

    return NextResponse.json({{ data: updated }});
  }} catch (error) {{
    if (error instanceof z.ZodError) {{
      return NextResponse.json(
        {{ error: 'Validation failed', details: error.errors }},
        {{ status: 422 }}
      );
    }}
    return NextResponse.json(
      {{ error: 'Internal server error' }},
      {{ status: 500 }}
    );
  }}
}}

// DELETE /{resource}/[id]
export async function DELETE(request: NextRequest) {{
  try {{
    const id = request.nextUrl.searchParams.get('id');

    if (!id) {{
      return NextResponse.json({{ error: 'ID required' }}, {{ status: 400 }});
    }}

    return NextResponse.json({{ message: 'Deleted successfully' }});
  }} catch (error) {{
    return NextResponse.json(
      {{ error: 'Internal server error' }},
      {{ status: 500 }}
    );
  }}
}}"""

    return instruction, code


def gen_react_hook():
    hooks = [
        ("useDebounce", "import { useState, useEffect } from 'react';\n\nexport function useDebounce<T>(value: T, delay: number = 500): T {\n  const [debouncedValue, setDebouncedValue] = useState<T>(value);\n\n  useEffect(() => {\n    const timer = setTimeout(() => setDebouncedValue(value), delay);\n    return () => clearTimeout(timer);\n  }, [value, delay]);\n\n  return debouncedValue;\n}"),
        ("useLocalStorage", "import { useState, useCallback } from 'react';\n\nexport function useLocalStorage<T>(key: string, initialValue: T): [T, (value: T | ((prev: T) => T)) => void, () => void] {\n  const [storedValue, setStoredValue] = useState<T>(() => {\n    try {\n      const item = window.localStorage.getItem(key);\n      return item ? JSON.parse(item) : initialValue;\n    } catch {\n      return initialValue;\n    }\n  });\n\n  const setValue = useCallback((value: T | ((prev: T) => T)) => {\n    setStoredValue(prev => {\n      const newValue = value instanceof Function ? value(prev) : value;\n      window.localStorage.setItem(key, JSON.stringify(newValue));\n      return newValue;\n    });\n  }, [key]);\n\n  const removeValue = useCallback(() => {\n    window.localStorage.removeItem(key);\n    setStoredValue(initialValue);\n  }, [key, initialValue]);\n\n  return [storedValue, setValue, removeValue];\n}"),
        ("useFetch", "import { useState, useEffect, useCallback } from 'react';\n\ninterface UseFetchResult<T> {\n  data: T | null;\n  loading: boolean;\n  error: Error | null;\n  refetch: () => void;\n}\n\nexport function useFetch<T>(url: string, options?: RequestInit): UseFetchResult<T> {\n  const [data, setData] = useState<T | null>(null);\n  const [loading, setLoading] = useState(true);\n  const [error, setError] = useState<Error | null>(null);\n\n  const fetchData = useCallback(async () => {\n    setLoading(true);\n    setError(null);\n    try {\n      const response = await fetch(url, options);\n      if (!response.ok) throw new Error(`HTTP ${response.status}`);\n      const json = await response.json();\n      setData(json);\n    } catch (err) {\n      setError(err instanceof Error ? err : new Error(String(err)));\n    } finally {\n      setLoading(false);\n    }\n  }, [url]);\n\n  useEffect(() => { fetchData(); }, [fetchData]);\n\n  return { data, loading, error, refetch: fetchData };\n}"),
        ("useIntersection", "import { useState, useEffect, useRef } from 'react';\n\nexport function useIntersection(options?: IntersectionObserverInit) {\n  const [isIntersecting, setIntersecting] = useState(false);\n  const ref = useRef<HTMLElement>(null);\n\n  useEffect(() => {\n    const observer = new IntersectionObserver(\n      ([entry]) => setIntersecting(entry.isIntersecting),\n      { threshold: 0.1, ...options }\n    );\n\n    if (ref.current) observer.observe(ref.current);\n    return () => observer.disconnect();\n  }, [options]);\n\n  return { ref, isIntersecting };\n}"),
        ("useMediaQuery", "import { useState, useEffect } from 'react';\n\nexport function useMediaQuery(query: string): boolean {\n  const [matches, setMatches] = useState(() => window.matchMedia(query).matches);\n\n  useEffect(() => {\n    const mediaQuery = window.matchMedia(query);\n    const handler = (e: MediaQueryListEvent) => setMatches(e.matches);\n    mediaQuery.addEventListener('change', handler);\n    return () => mediaQuery.removeEventListener('change', handler);\n  }, [query]);\n\n  return matches;\n}"),
    ]
    name, code = random.choice(hooks)
    return f"Create a TypeScript React custom hook called {name} with proper types and cleanup.", code


# ── SQL ────────────────────────────────────────────────────────

def gen_sql_queries():
    tables = random.sample(["users", "products", "orders", "order_items", "categories", "reviews", "payments", "coupons", "addresses", "inventory"], random.randint(2, 4))
    query_type = random.choice(["analytics", "report", "search", "aggregation", "join", "CTE", "window"])

    if query_type == "analytics":
        instruction = f"Write an SQL query to analyze revenue trends by month with year-over-year comparison, using {', '.join(tables)}."
        code = f"""-- Monthly Revenue with Year-over-Year Comparison
WITH monthly_revenue AS (
    SELECT
        DATE_TRUNC('month', o.created_at) AS month,
        EXTRACT(YEAR FROM o.created_at) AS year,
        COUNT(DISTINCT o.id) AS total_orders,
        COUNT(DISTINCT o.user_id) AS unique_customers,
        SUM(o.total) AS revenue,
        AVG(o.total) AS avg_order_value,
        SUM(oi.quantity) AS total_items_sold
    FROM orders o
    JOIN order_items oi ON oi.order_id = o.id
    WHERE o.status = 'completed'
    GROUP BY DATE_TRUNC('month', o.created_at), EXTRACT(YEAR FROM o.created_at)
),
with_comparison AS (
    SELECT
        mr.*,
        LAG(mr.revenue) OVER (ORDER BY mr.month) AS prev_month_revenue,
        LAG(mr.revenue, 12) OVER (ORDER BY mr.month) AS prev_year_revenue
    FROM monthly_revenue mr
)
SELECT
    TO_CHAR(month, 'YYYY-MM') AS period,
    total_orders,
    unique_customers,
    ROUND(revenue, 2) AS revenue,
    ROUND(avg_order_value, 2) AS avg_order_value,
    total_items_sold,
    ROUND(((revenue - prev_month_revenue) / NULLIF(prev_month_revenue, 0)) * 100, 2) AS mom_growth_pct,
    ROUND(((revenue - prev_year_revenue) / NULLIF(prev_year_revenue, 0)) * 100, 2) AS yoy_growth_pct
FROM with_comparison
ORDER BY month DESC;"""
    elif query_type == "CTE":
        instruction = "Write an SQL query using recursive CTE to find all subcategories and their product counts."
        code = """-- Recursive Category Tree with Product Counts
WITH RECURSIVE category_tree AS (
    -- Base case: root categories
    SELECT
        c.id,
        c.name,
        c.parent_id,
        c.name::text AS path,
        0 AS depth
    FROM categories c
    WHERE c.parent_id IS NULL

    UNION ALL

    -- Recursive case: child categories
    SELECT
        c.id,
        c.name,
        c.parent_id,
        ct.path || ' > ' || c.name,
        ct.depth + 1
    FROM categories c
    JOIN category_tree ct ON c.parent_id = ct.id
),
category_products AS (
    SELECT
        ct.id,
        ct.name,
        ct.path,
        ct.depth,
        COUNT(DISTINCT p.id) AS direct_products,
        SUM(CASE WHEN p.is_active THEN 1 ELSE 0 END) AS active_products,
        COALESCE(AVG(p.price), 0) AS avg_price,
        COALESCE(MIN(p.price), 0) AS min_price,
        COALESCE(MAX(p.price), 0) AS max_price
    FROM category_tree ct
    LEFT JOIN products p ON p.category_id = ct.id
    GROUP BY ct.id, ct.name, ct.path, ct.depth
)
SELECT
    REPEAT('  ', depth) || name AS category,
    path,
    direct_products,
    active_products,
    ROUND(avg_price, 2) AS avg_price,
    min_price,
    max_price
FROM category_products
ORDER BY path;"""
    elif query_type == "window":
        instruction = "Write an SQL query using window functions to rank products by sales and compute running totals."
        code = """-- Product Sales Rankings with Running Totals
SELECT
    p.id,
    p.name,
    c.name AS category,
    COUNT(oi.id) AS times_sold,
    SUM(oi.quantity) AS total_qty_sold,
    ROUND(SUM(oi.quantity * oi.price), 2) AS total_revenue,
    RANK() OVER (ORDER BY SUM(oi.quantity * oi.price) DESC) AS revenue_rank,
    RANK() OVER (PARTITION BY p.category_id ORDER BY SUM(oi.quantity) DESC) AS category_rank,
    ROUND(
        SUM(SUM(oi.quantity * oi.price)) OVER (ORDER BY SUM(oi.quantity * oi.price) DESC),
        2
    ) AS running_total_revenue,
    ROUND(
        SUM(oi.quantity * oi.price) / NULLIF(SUM(SUM(oi.quantity * oi.price)) OVER (), 0) * 100,
        2
    ) AS revenue_share_pct,
    NTILE(4) OVER (ORDER BY SUM(oi.quantity * oi.price) DESC) AS revenue_quartile
FROM products p
JOIN order_items oi ON oi.product_id = p.id
JOIN orders o ON o.id = oi.order_id
JOIN categories c ON c.id = p.category_id
WHERE o.status = 'completed'
    AND o.created_at >= CURRENT_DATE - INTERVAL '90 days'
GROUP BY p.id, p.name, c.name, p.category_id
HAVING SUM(oi.quantity) > 0
ORDER BY total_revenue DESC
LIMIT 50;"""
    else:
        instruction = "Write SQL queries for a comprehensive user engagement report with cohort analysis."
        code = """-- User Engagement Report with Cohort Analysis
WITH user_cohorts AS (
    SELECT
        u.id AS user_id,
        DATE_TRUNC('month', u.created_at) AS cohort_month,
        DATE_TRUNC('month', o.created_at) AS order_month
    FROM users u
    LEFT JOIN orders o ON o.user_id = u.id AND o.status = 'completed'
),
cohort_data AS (
    SELECT
        cohort_month,
        order_month,
        COUNT(DISTINCT user_id) AS users,
        EXTRACT(MONTH FROM AGE(order_month, cohort_month))::int AS months_since_signup
    FROM user_cohorts
    WHERE order_month IS NOT NULL
    GROUP BY cohort_month, order_month
),
cohort_sizes AS (
    SELECT cohort_month, COUNT(DISTINCT user_id) AS cohort_size
    FROM user_cohorts
    GROUP BY cohort_month
)
SELECT
    TO_CHAR(cd.cohort_month, 'YYYY-MM') AS cohort,
    cs.cohort_size,
    cd.months_since_signup AS month_n,
    cd.users AS active_users,
    ROUND(cd.users::decimal / cs.cohort_size * 100, 2) AS retention_pct
FROM cohort_data cd
JOIN cohort_sizes cs ON cs.cohort_month = cd.cohort_month
WHERE cd.months_since_signup <= 12
ORDER BY cd.cohort_month, cd.months_since_signup;"""

    return instruction, code


# ── DevOps / Docker / CI ──────────────────────────────────────

def gen_devops():
    configs = [
        ("Docker Compose for a full-stack app with Nginx, Laravel, PostgreSQL, Redis, and Minio", """version: '3.8'

services:
  nginx:
    image: nginx:alpine
    ports:
      - "80:80"
      - "443:443"
    volumes:
      - ./nginx/conf.d:/etc/nginx/conf.d
      - ./nginx/ssl:/etc/nginx/ssl
      - ./app:/var/www/html
    depends_on:
      - app
    networks:
      - frontend
    restart: unless-stopped

  app:
    build:
      context: .
      dockerfile: docker/Dockerfile
      args:
        PHP_VERSION: '8.3'
    volumes:
      - ./app:/var/www/html
      - ./docker/php.ini:/usr/local/etc/php/conf.d/custom.ini
    environment:
      - DB_HOST=postgres
      - DB_DATABASE=app
      - DB_USERNAME=app
      - DB_PASSWORD=${DB_PASSWORD}
      - REDIS_HOST=redis
      - CACHE_DRIVER=redis
      - SESSION_DRIVER=redis
      - QUEUE_CONNECTION=redis
      - AWS_ENDPOINT=http://minio:9000
      - AWS_BUCKET=uploads
    depends_on:
      postgres:
        condition: service_healthy
      redis:
        condition: service_healthy
    networks:
      - frontend
      - backend
    restart: unless-stopped

  queue:
    build:
      context: .
      dockerfile: docker/Dockerfile
    command: php artisan queue:work --tries=3 --timeout=90
    volumes:
      - ./app:/var/www/html
    environment:
      - DB_HOST=postgres
      - REDIS_HOST=redis
    depends_on:
      - app
    networks:
      - backend
    restart: unless-stopped

  scheduler:
    build:
      context: .
      dockerfile: docker/Dockerfile
    command: sh -c "while true; do php artisan schedule:run; sleep 60; done"
    volumes:
      - ./app:/var/www/html
    depends_on:
      - app
    networks:
      - backend
    restart: unless-stopped

  postgres:
    image: postgres:16-alpine
    environment:
      POSTGRES_DB: app
      POSTGRES_USER: app
      POSTGRES_PASSWORD: ${DB_PASSWORD}
    volumes:
      - postgres_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U app"]
      interval: 10s
      timeout: 5s
      retries: 5
    networks:
      - backend
    restart: unless-stopped

  redis:
    image: redis:7-alpine
    command: redis-server --requirepass ${REDIS_PASSWORD}
    volumes:
      - redis_data:/data
    healthcheck:
      test: ["CMD", "redis-cli", "-a", "${REDIS_PASSWORD}", "ping"]
      interval: 10s
      timeout: 5s
      retries: 5
    networks:
      - backend
    restart: unless-stopped

  minio:
    image: minio/minio:latest
    command: server /data --console-address ":9001"
    environment:
      MINIO_ROOT_USER: ${MINIO_USER}
      MINIO_ROOT_PASSWORD: ${MINIO_PASSWORD}
    volumes:
      - minio_data:/data
    ports:
      - "9001:9001"
    networks:
      - backend
    restart: unless-stopped

volumes:
  postgres_data:
  redis_data:
  minio_data:

networks:
  frontend:
  backend:"""),
        ("GitHub Actions CI/CD pipeline for a Laravel application with tests, static analysis, and deployment", """name: CI/CD Pipeline

on:
  push:
    branches: [main, develop]
  pull_request:
    branches: [main]

env:
  PHP_VERSION: '8.3'
  NODE_VERSION: '20'

jobs:
  tests:
    runs-on: ubuntu-latest
    services:
      postgres:
        image: postgres:16
        env:
          POSTGRES_DB: testing
          POSTGRES_USER: test
          POSTGRES_PASSWORD: test
        ports:
          - 5432:5432
        options: >-
          --health-cmd pg_isready
          --health-interval 10s
          --health-timeout 5s
          --health-retries 5
      redis:
        image: redis:7
        ports:
          - 6379:6379

    steps:
      - uses: actions/checkout@v4

      - name: Setup PHP
        uses: shivammathur/setup-php@v2
        with:
          php-version: ${{ env.PHP_VERSION }}
          extensions: pdo_pgsql, redis, gd, zip
          coverage: xdebug

      - name: Cache Composer
        uses: actions/cache@v4
        with:
          path: vendor
          key: composer-${{ hashFiles('composer.lock') }}
          restore-keys: composer-

      - name: Install Dependencies
        run: composer install --no-interaction --prefer-dist

      - name: Setup Environment
        run: |
          cp .env.testing .env
          php artisan key:generate

      - name: Run Migrations
        run: php artisan migrate --force
        env:
          DB_HOST: localhost
          DB_DATABASE: testing
          DB_USERNAME: test
          DB_PASSWORD: test

      - name: Run Tests
        run: php artisan test --coverage --min=80
        env:
          DB_HOST: localhost
          DB_DATABASE: testing

      - name: Static Analysis
        run: ./vendor/bin/phpstan analyse --memory-limit=512M

      - name: Code Style
        run: ./vendor/bin/pint --test

  frontend:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-node@v4
        with:
          node-version: ${{ env.NODE_VERSION }}
          cache: npm

      - run: npm ci
      - run: npm run lint
      - run: npm run build
      - run: npm run test

  deploy:
    needs: [tests, frontend]
    if: github.ref == 'refs/heads/main' && github.event_name == 'push'
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Deploy to Production
        uses: appleboy/ssh-action@v1
        with:
          host: ${{ secrets.SERVER_HOST }}
          username: ${{ secrets.SERVER_USER }}
          key: ${{ secrets.SSH_KEY }}
          script: |
            cd /var/www/app
            git pull origin main
            composer install --no-dev --optimize-autoloader
            php artisan migrate --force
            php artisan config:cache
            php artisan route:cache
            php artisan view:cache
            php artisan queue:restart
            sudo systemctl reload nginx"""),
    ]
    instr, code = random.choice(configs)
    return f"Write a {instr}", code


# ── CSS / Tailwind ─────────────────────────────────────────────

def gen_css():
    styles = [
        ("CSS Grid dashboard layout with responsive sidebar, header, and main content area", """/* Dashboard Layout with CSS Grid */
.dashboard {
  display: grid;
  grid-template-columns: 240px 1fr;
  grid-template-rows: 64px 1fr;
  grid-template-areas:
    "sidebar header"
    "sidebar main";
  min-height: 100vh;
}

.dashboard__header {
  grid-area: header;
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0 24px;
  background: white;
  border-bottom: 1px solid #e5e7eb;
  position: sticky;
  top: 0;
  z-index: 10;
}

.dashboard__sidebar {
  grid-area: sidebar;
  background: #1e293b;
  color: white;
  padding: 20px 0;
  overflow-y: auto;
  position: sticky;
  top: 0;
  height: 100vh;
}

.dashboard__main {
  grid-area: main;
  padding: 24px;
  background: #f8fafc;
  overflow-y: auto;
}

.dashboard__nav-item {
  display: flex;
  align-items: center;
  gap: 12px;
  padding: 10px 24px;
  color: #94a3b8;
  text-decoration: none;
  transition: all 0.15s;
  border-left: 3px solid transparent;
}

.dashboard__nav-item:hover {
  background: rgba(255, 255, 255, 0.05);
  color: white;
}

.dashboard__nav-item--active {
  color: #60a5fa;
  border-left-color: #60a5fa;
  background: rgba(96, 165, 250, 0.1);
}

/* Stats Grid */
.stats-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(240px, 1fr));
  gap: 16px;
  margin-bottom: 24px;
}

.stat-card {
  background: white;
  border-radius: 12px;
  padding: 20px;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.1);
}

.stat-card__value {
  font-size: 2rem;
  font-weight: 700;
  line-height: 1.2;
}

.stat-card__label {
  font-size: 0.875rem;
  color: #64748b;
  margin-top: 4px;
}

.stat-card__trend {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-size: 0.75rem;
  font-weight: 600;
  padding: 2px 8px;
  border-radius: 9999px;
  margin-top: 8px;
}

.stat-card__trend--up {
  background: #dcfce7;
  color: #16a34a;
}

.stat-card__trend--down {
  background: #fef2f2;
  color: #dc2626;
}

/* Responsive */
@media (max-width: 768px) {
  .dashboard {
    grid-template-columns: 1fr;
    grid-template-rows: 64px 1fr;
    grid-template-areas:
      "header"
      "main";
  }

  .dashboard__sidebar {
    position: fixed;
    left: -240px;
    width: 240px;
    transition: left 0.3s;
    z-index: 20;
  }

  .dashboard__sidebar--open {
    left: 0;
  }
}"""),
        ("CSS animations and transitions for a modern UI with entrance animations, hover effects, and loading states", """/* Entrance Animations */
@keyframes fadeInUp {
  from {
    opacity: 0;
    transform: translateY(20px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

@keyframes fadeInLeft {
  from {
    opacity: 0;
    transform: translateX(-20px);
  }
  to {
    opacity: 1;
    transform: translateX(0);
  }
}

@keyframes scaleIn {
  from {
    opacity: 0;
    transform: scale(0.95);
  }
  to {
    opacity: 1;
    transform: scale(1);
  }
}

@keyframes slideDown {
  from {
    opacity: 0;
    max-height: 0;
  }
  to {
    opacity: 1;
    max-height: 500px;
  }
}

.animate-fade-in-up {
  animation: fadeInUp 0.4s ease-out forwards;
}

.animate-fade-in-left {
  animation: fadeInLeft 0.3s ease-out forwards;
}

.animate-scale-in {
  animation: scaleIn 0.2s ease-out forwards;
}

/* Staggered children animations */
.stagger-children > * {
  opacity: 0;
  animation: fadeInUp 0.4s ease-out forwards;
}

.stagger-children > *:nth-child(1) { animation-delay: 0.05s; }
.stagger-children > *:nth-child(2) { animation-delay: 0.1s; }
.stagger-children > *:nth-child(3) { animation-delay: 0.15s; }
.stagger-children > *:nth-child(4) { animation-delay: 0.2s; }
.stagger-children > *:nth-child(5) { animation-delay: 0.25s; }

/* Hover Effects */
.hover-lift {
  transition: transform 0.2s, box-shadow 0.2s;
}

.hover-lift:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 25px rgba(0, 0, 0, 0.1);
}

/* Loading States */
@keyframes shimmer {
  0% { background-position: -200% 0; }
  100% { background-position: 200% 0; }
}

.skeleton {
  background: linear-gradient(
    90deg,
    #f0f0f0 25%,
    #e0e0e0 50%,
    #f0f0f0 75%
  );
  background-size: 200% 100%;
  animation: shimmer 1.5s infinite;
  border-radius: 4px;
}

@keyframes spin {
  to { transform: rotate(360deg); }
}

.spinner {
  width: 24px;
  height: 24px;
  border: 3px solid #e5e7eb;
  border-top-color: #3b82f6;
  border-radius: 50%;
  animation: spin 0.8s linear infinite;
}

/* Pulse dot */
@keyframes pulse-ring {
  0% { transform: scale(0.5); opacity: 1; }
  100% { transform: scale(1.5); opacity: 0; }
}

.pulse-dot {
  position: relative;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #22c55e;
}

.pulse-dot::before {
  content: '';
  position: absolute;
  inset: 0;
  border-radius: 50%;
  background: inherit;
  animation: pulse-ring 1.5s ease-out infinite;
}"""),
    ]
    instr, code = random.choice(styles)
    return f"Write {instr}", code


# ── Main generator ─────────────────────────────────────────────

GENERATORS = [
    (gen_php_model, 25),          # 25%
    (gen_php_controller, 15),     # 15%
    (gen_php_migration, 10),      # 10%
    (gen_react_component, 10),    # 10%
    (gen_nextjs_api, 8),          # 8%
    (gen_react_hook, 5),          # 5%
    (gen_sql_queries, 10),        # 10%
    (gen_devops, 5),              # 5%
    (gen_css, 5),                 # 5%
]

# Static examples add variety
STATIC_GENERATORS = []

def add_static(topic, code):
    STATIC_GENERATORS.append((f"Implement a {topic} in Python with full methods and type hints.", code))

for name, code in PYTHON_TOPICS:
    add_static(name, code)
for name, code in PYTHON_ASYNC:
    add_static(name, code)
for name, code in PYTHON_DATA_STRUCTURES:
    add_static(name, code)


def generate_example():
    """Generate one training example."""
    # 7% chance of static example
    if random.random() < 0.07 and STATIC_GENERATORS:
        instr, out = random.choice(STATIC_GENERATORS)
        # Add variation
        variant = random.choice(["", " with error handling", " with logging", " with tests", " with documentation", " following best practices", " optimized for performance"])
        return {"instruction": instr + variant, "output": out}

    # Weighted random generator pick
    total_weight = sum(w for _, w in GENERATORS)
    r = random.uniform(0, total_weight)
    cumulative = 0
    for gen, weight in GENERATORS:
        cumulative += weight
        if r <= cumulative:
            instr, out = gen()
            return {"instruction": instr, "output": out}

    instr, out = GENERATORS[0][0]()
    return {"instruction": instr, "output": out}


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "large_coding_dataset.jsonl")
    target_bytes = TARGET_SIZE_MB * 1024 * 1024

    print(f"Generating ~{TARGET_SIZE_MB}MB dataset → {output_path}")
    print(f"Target: {target_bytes:,} bytes")

    total_bytes = 0
    count = 0
    start = time.time()
    seen_hashes = set()

    with open(output_path, "w") as f:
        while total_bytes < target_bytes:
            example = generate_example()

            # Dedup via hash
            h = hashlib.md5(example["instruction"].encode()).hexdigest()[:12]
            if h in seen_hashes:
                continue
            seen_hashes.add(h)

            line = json.dumps(example, ensure_ascii=False) + "\n"
            f.write(line)
            total_bytes += len(line.encode("utf-8"))
            count += 1

            if count % 5000 == 0:
                elapsed = time.time() - start
                mb_done = total_bytes / 1024 / 1024
                pct = total_bytes / target_bytes * 100
                rate = mb_done / max(elapsed, 0.001)
                eta = (target_bytes - total_bytes) / 1024 / 1024 / max(rate, 0.001)
                print(f"  {count:>8,} examples | {mb_done:.1f} MB ({pct:.1f}%) | {rate:.1f} MB/s | ETA: {eta:.0f}s")

    elapsed = time.time() - start
    final_mb = total_bytes / 1024 / 1024
    print(f"\nDone! {count:,} examples | {final_mb:.1f} MB | {elapsed:.1f}s")
    return output_path, count, final_mb


if __name__ == "__main__":
    main()
