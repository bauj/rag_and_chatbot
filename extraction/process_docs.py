"""
Documentation Processor — extracts HTML docs (Sphinx/Doxygen) into ChromaDB.
Modules are fully config-driven via config.json. No hardcoded defaults.
"""

import collections
import json
import re
import gc
from pathlib import Path
from typing import List, Dict, Optional, Iterator
from bs4 import BeautifulSoup, NavigableString, Tag
from dataclasses import dataclass, asdict
import os

from html_parser import (
    _split_into_sections as _html_split_into_sections,
    extract_sections_with_soup as _html_extract_sections_with_soup,
    get_page_title,
    has_memitems,
    extract_memitems_with_soup,
    extract_class_summary,
    html_to_markdown,
)

# For token-aware chunking
try:
    from transformers import AutoTokenizer
    TOKENIZER_AVAILABLE = True
except ImportError:
    TOKENIZER_AVAILABLE = False
    print("WARNING: transformers not installed - using character-based chunking")
    print("   Install: pip install transformers")

@dataclass
class DocumentChunk:
    """Represents a chunk of documentation"""
    title: str
    content: str
    url: str
    doc_type: str
    hierarchy: str
    chunk_id: int
    module: str  # e.g. MODULE_A, MODULE_B
    doc_category: str  # 'dev', 'user', 'methodology'
    metadata: Dict  # Extended metadata including code blocks, quality score, parent doc

class DocumentationProcessor:
    """Process multiple documentation modules from local HTML directories"""

    @classmethod
    def from_config_file(cls, config_path: str):
        """Create processor from JSON config file"""
        with open(config_path) as f:
            config = json.load(f)
        # Pass the whole config so __init__ applies embedding/chunking/quality
        # overrides BEFORE loading the tokenizer (it must match embedding.model).
        processor = cls(config)

        # Load modules
        for module_name, module_config in config.get("modules", {}).items():
            processor.add_module(
                name=module_name,
                description=module_config.get("description", ""),
                dev_path=module_config.get("dev_path", ""),
                user_path=module_config.get("user_path", ""),
                methodology_path=module_config.get("methodology_path", ""),
                url_for_sources_citation=module_config.get("url_for_sources_citation", "")
            )

        return processor

    def __init__(self, project_name_or_config=None, output_dir: str = "", use_token_chunking: bool = False, project_name: str = None):
        # Support being called with a config dict as the first positional argument
        if isinstance(project_name_or_config, dict):
            config = project_name_or_config
            project_name = config.get("project_name", "docs")
            output_dir = config.get("output_dir", output_dir)
            use_token_chunking = config.get("use_token_chunking", use_token_chunking)
        else:
            # Legacy positional: first arg is project_name string
            if project_name_or_config is not None:
                project_name = project_name_or_config
            elif project_name is None:
                project_name = "docs"
            config = {}

        if " " in project_name:
            raise ValueError(
                f"project_name must not contain spaces: {project_name!r}. "
                "Use underscores instead (e.g. 'my_project')."
            )
        self.project_name = project_name
        self._embedding_model = "all-MiniLM-L6-v2"
        self._embedding_type = "local"
        self._embedding_base_url = None
        self._embedding_api_key = None
        if not output_dir:
            output_dir = f"./{project_name}_docs_extracted"
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.modules = {}  # No hardcoded defaults
        self.MODULE_INFO = {}

        # Configurable parameters (can be overridden from config file)
        self.max_tokens = None  # None = derive from the embedding model's max_seq_length
        self.overlap_tokens = 50
        self.char_chunk_size = 1000
        self.char_overlap = 200
        self.quality_threshold = 0.3
        self.quality_min_score = 0.3
        self.min_word_count = 50
        self.quality_min_words = 50
        self.substantial_word_count = 100
        self.quality_substantial_words = 100

        # Apply config dict overrides if provided
        if config:
            if "embedding" in config:
                emb = config["embedding"]
                self._embedding_model = emb.get("model", self._embedding_model)
                self._embedding_type = emb.get("type", "local")
                self._embedding_base_url = emb.get("base_url", None)
                self._embedding_api_key = emb.get("api_key", None)
            if "chunking" in config:
                chunking = config["chunking"]
                if "max_tokens" in chunking:
                    self.max_tokens = chunking["max_tokens"]
                if "overlap_tokens" in chunking:
                    self.overlap_tokens = chunking["overlap_tokens"]
                if "char_chunk_size" in chunking:
                    self.char_chunk_size = chunking["char_chunk_size"]
                if "char_overlap" in chunking:
                    self.char_overlap = chunking["char_overlap"]
            if "quality" in config:
                quality = config["quality"]
                if "min_score" in quality:
                    self.quality_min_score = quality["min_score"]
                    self.quality_threshold = quality["min_score"]
                if "min_word_count" in quality:
                    self.quality_min_words = quality["min_word_count"]
                    self.min_word_count = quality["min_word_count"]
                if "substantial_word_count" in quality:
                    self.quality_substantial_words = quality["substantial_word_count"]
                    self.substantial_word_count = quality["substantial_word_count"]

        # Page index entries collected during processing
        self._page_index_entries: List[dict] = []

        # Initialize tokenizer for token-aware chunking
        self.use_token_chunking = use_token_chunking and TOKENIZER_AVAILABLE
        self.tokenizer = None
        # Input length (in tokens, special tokens included) beyond which the
        # embedding model silently truncates. Not the embedding *dimension*:
        # all-MiniLM-L6-v2 outputs 384-d vectors but reads only 256 tokens.
        self.model_max_seq_length: Optional[int] = None
        if self.use_token_chunking:
            self._init_tokenizer()

    def _init_tokenizer(self) -> None:
        """Load the embedding model's tokenizer and its real input-length limit,
        then clamp max_tokens so chunks are never truncated at embedding time."""
        name = self._embedding_model
        try:
            if self._embedding_type == "local":
                # Load through sentence-transformers, exactly as the embedding
                # function does: it resolves short names ('all-MiniLM-L6-v2' ->
                # 'sentence-transformers/all-MiniLM-L6-v2', which AutoTokenizer
                # cannot) and exposes the max_seq_length it truncates at, which
                # can be lower than the tokenizer's own model_max_length.
                from sentence_transformers import SentenceTransformer
                st_model = SentenceTransformer(name, device="cpu")
                self.tokenizer = st_model.tokenizer
                self.model_max_seq_length = st_model.max_seq_length
                del st_model
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(name)
                self.model_max_seq_length = self.tokenizer.model_max_length
        except Exception as e:
            print(f"Failed to load tokenizer for {name}: {e}")
            print("  Falling back to character-based chunking")
            self.use_token_chunking = False
            self.tokenizer = None
            self.model_max_seq_length = None
            return

        # Tokenizers without a configured limit report a huge sentinel value.
        if not self.model_max_seq_length or self.model_max_seq_length > 100_000:
            self.model_max_seq_length = 512

        # Chunk budget excludes the special tokens ([CLS]/[SEP]) added at encode time.
        budget = self.model_max_seq_length - self.tokenizer.num_special_tokens_to_add()
        if self.max_tokens is None:
            self.max_tokens = budget
        elif self.max_tokens > budget:
            print(f"  WARNING: chunking.max_tokens={self.max_tokens} exceeds what {name} "
                  f"can embed ({self.model_max_seq_length} tokens incl. special tokens); "
                  f"using {budget}")
            self.max_tokens = budget
        if self.overlap_tokens >= self.max_tokens:
            self.overlap_tokens = self.max_tokens // 4
        print(f"Token-aware chunking enabled ({name}, max_seq_length="
              f"{self.model_max_seq_length}, chunk size {self.max_tokens} tokens)")

    @property
    def collection_name(self) -> str:
        return f"{self.project_name}_documentation"

    @property
    def docs_jsonl_path(self) -> Path:
        return self.output_dir / f"{self.project_name}_docs.jsonl"

    @property
    def docs_json_path(self) -> Path:
        return self.output_dir / f"{self.project_name}_docs.json"

    def add_module(self, name: str = None, description: str = "", dev_path: str = None, user_path: str = None, methodology_path: str = None, module_name: str = None, url_for_sources_citation: str = ""):
        """Add a module with dev and/or user docs"""
        # Support both positional (old API: module_name) and keyword (new API: name)
        if name is None and module_name is not None:
            name = module_name
        if name is None:
            return False

        if name not in self.modules:
            self.modules[name] = {}

        if name not in self.MODULE_INFO:
            self.MODULE_INFO[name] = {}

        if description:
            self.MODULE_INFO[name]['description'] = description

        if url_for_sources_citation:
            self.MODULE_INFO[name]['url_for_sources_citation'] = url_for_sources_citation

        if dev_path:
            path = Path(dev_path)
            if path.exists():
                self.modules[name]['dev'] = path
                print(f"OK: Added {name} dev docs: {dev_path}")
            else:
                print(f"Warning: Dev path not found for {name}: {dev_path}")

        if user_path:
            path = Path(user_path)
            if path.exists():
                self.modules[name]['user'] = path
                print(f"OK: Added {name} user docs: {user_path}")
            else:
                print(f"Warning: User path not found for {name}: {user_path}")

        if methodology_path:
            path = Path(methodology_path)
            if path.exists():
                self.modules[name]['methodology'] = path
                print(f"OK: Added {name} methodology docs: {methodology_path}")
            else:
                print(f"Warning: Methodology path not found for {name}: {methodology_path}")

        return bool(self.modules[name])

    def find_html_files(self, doc_path: Path) -> List[Path]:
        """
        Find the HTML files worth indexing, skipping generator-produced
        navigation and source-browser pages.

        Doxygen and Sphinx both emit two kinds of page that answer no
        documentation question but score well against keyword search, because
        they are dense with identifier tokens and nothing else:

          - source browsers (Doxygen SOURCE_BROWSER, Sphinx viewcode) — raw
            code plus licence headers. The declaring page already carries the
            documentation, and anyone wanting the code opens the file.
          - index pages — alphabetical member lists, class lists, inheritance
            trees, directory listings. Link soup with no prose.

        Measured on the SHAPER corpus before this filter: source browsers were
        3,982 chunks and navigation pages 1,231, together 27.9% of the index
        and 38% of its text. Four of fifteen reranked chunks on one evaluation
        question were source dumps, one of them scoring 0.71 on GPL boilerplate.

        Match generated pages exactly rather than by substring — a documented
        class called 'Search', or a page named sourceControl.html, is ordinary
        content. Sphinx's auto_examples/ and examples/ are real documentation
        and must survive; only _modules/ (viewcode) is dropped.
        """
        return [
            path for path in doc_path.rglob("*")
            if path.is_file()
            and path.suffix.lower() in (".html", ".htm")
            and not self._is_generated_page(path)
        ]

    # Exact filenames emitted by Doxygen and Sphinx as navigation.
    _GENERATED_PAGE_NAMES = frozenset({
        'annotated.html', 'classes.html', 'hierarchy.html', 'files.html',
        'namespaces.html', 'namespacemembers.html', 'functions.html',
        'globals.html', 'pages.html', 'modules.html', 'todo.html',
        'deprecated.html', 'bug.html', 'inherits.html',
        'genindex.html', 'search.html', 'py-modindex.html', 'modindex.html',
    })

    # Families of generated pages: Doxygen splits its member indexes by letter
    # and category (functions_func.html, globals_vars.html) and names directory
    # pages by hash (dir_a1b2c3.html).
    _GENERATED_PAGE_PATTERNS = (
        re.compile(r'^[^/]*_source\.html$'),
        re.compile(r'^(functions|globals|namespacemembers|classmembers)_[\w]*\.html$'),
        re.compile(r'^dir_[0-9a-f]+\.html$'),
    )

    @classmethod
    def _is_generated_page(cls, path: Path) -> bool:
        """True for a navigation or source-browser page — see find_html_files."""
        name = path.name
        if name in cls._GENERATED_PAGE_NAMES:
            return True
        if any(pattern.match(name) for pattern in cls._GENERATED_PAGE_PATTERNS):
            return True
        # Sphinx viewcode lives in a _modules/ directory; its content duplicates
        # docstrings already rendered on the API pages.
        return '_modules' in path.parts

    def extract_content_doxygen(self, soup: BeautifulSoup) -> Dict:
        """Extract content from Doxygen HTML"""
        content_dict = {'title': '', 'content': ''}

        title = soup.find('title')
        if title:
            content_dict['title'] = title.get_text(strip=True)

        # Doxygen uses 'contents' class
        contents = soup.find('div', class_='contents')
        if contents:
            for tag in contents.find_all(['script', 'style', 'noscript']):
                tag.decompose()
            content_dict['content'] = html_to_markdown(contents)
        else:
            body = soup.find('body')
            if body:
                content_dict['content'] = body.get_text(separator='\n', strip=True)

        return content_dict

    def extract_content_sphinx(self, soup: BeautifulSoup) -> Dict:
        """Extract content from Sphinx HTML"""
        content_dict = {'title': '', 'content': ''}

        title = soup.find('title')
        if title:
            content_dict['title'] = title.get_text(strip=True)

        # Sphinx uses different classes
        # Try common Sphinx content containers
        content_areas = [
            soup.find('div', role='main'),
            soup.find('div', class_='document'),
            soup.find('div', class_='body'),
            soup.find('div', class_='section'),
            soup.find('article'),
        ]

        for area in content_areas:
            if area:
                # Remove navigation, sidebars
                for tag in area.find_all(['script', 'style', 'noscript', 'nav']):
                    tag.decompose()
                for cls in ['sphinxsidebar', 'related', 'footer']:
                    for elem in area.find_all(class_=cls):
                        elem.decompose()

                content_dict['content'] = html_to_markdown(area)
                break

        # Fallback
        if not content_dict['content']:
            body = soup.find('body')
            if body:
                content_dict['content'] = body.get_text(separator='\n', strip=True)

        return content_dict

    def determine_doc_type(self, filepath: Path, doc_category: str) -> str:
        """Determine doc type from filename and category"""
        name = filepath.name.lower()

        if doc_category == 'dev':
            # Doxygen structure
            if name.startswith('class') or name.startswith('struct'):
                return 'class'
            elif name.startswith('namespace'):
                return 'namespace'
            elif 'modules' in name or 'group' in name:
                return 'module'
            else:
                return 'page'
        elif doc_category == 'user':
            # Sphinx structure (user docs)
            if 'tutorial' in name:
                return 'tutorial'
            elif 'guide' in name or 'howto' in name:
                return 'guide'
            elif 'api' in name or 'reference' in name:
                return 'reference'
            else:
                return 'page'
        else:
            # Sphinx structure (methodology docs)
            if 'tutorial' in name:
                return 'tutorial'
            elif 'guide' in name or 'howto' in name:
                return 'guide'
            elif 'api' in name or 'reference' in name:
                return 'reference'
            else:
                return 'page'

    def chunk_text_by_tokens(self, text: str, max_tokens: Optional[int] = None, overlap_tokens: Optional[int] = None) -> List[str]:
        """Split text into chunks based on token count (defaults: self.max_tokens / self.overlap_tokens)"""
        if not self.tokenizer:
            # Fallback to character-based
            return self.chunk_text_by_chars(text)
        max_tokens = max_tokens or self.max_tokens
        overlap_tokens = self.overlap_tokens if overlap_tokens is None else overlap_tokens

        # Tokenize
        tokens = self.tokenizer.encode(text, add_special_tokens=False)

        if len(tokens) <= max_tokens:
            return [text]

        chunks = []
        start = 0

        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]

            # Decode back to text
            chunk_text = self.tokenizer.decode(chunk_tokens, skip_special_tokens=True)

            # Try to find semantic boundary in last part of chunk
            if end < len(tokens):
                # Look for sentence/paragraph breaks in decoded text
                last_100_chars = chunk_text[-100:] if len(chunk_text) > 100 else chunk_text
                last_period = last_100_chars.rfind('.')
                last_newline = last_100_chars.rfind('\n')

                if last_period > 0 or last_newline > 0:
                    break_point = max(last_period, last_newline)
                    # Re-encode to find token position
                    trimmed_text = chunk_text[:-(100 - break_point)]
                    trimmed_tokens = self.tokenizer.encode(trimmed_text, add_special_tokens=False)
                    end = start + len(trimmed_tokens)
                    chunk_text = trimmed_text

            chunks.append(chunk_text.strip())
            if end >= len(tokens):
                break  # last chunk: stepping back by the overlap would loop forever
            # Always advance, even if a boundary trim left end within the overlap.
            start = max(end - overlap_tokens, start + 1)

        return chunks

    def chunk_text_by_chars(self, text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into chunks (character-based fallback)"""
        if len(text) <= chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + chunk_size
            if end < len(text):
                last_period = text.rfind('.', end - 100, end)
                last_newline = text.rfind('\n', end - 100, end)
                break_point = max(last_period, last_newline)
                if break_point > start:
                    end = break_point + 1

            chunks.append(text[start:end].strip())
            start = end - overlap

        return chunks

    def chunk_text(self, text: str) -> List[str]:
        """Split text into chunks (uses token-aware if available)"""
        if self.use_token_chunking:
            return self.chunk_text_by_tokens(text, max_tokens=self.max_tokens, overlap_tokens=self.overlap_tokens)
        else:
            return self.chunk_text_by_chars(text, chunk_size=self.char_chunk_size, overlap=self.char_overlap)

    def extract_code_blocks(self, soup: BeautifulSoup) -> List[str]:
        """Extract code blocks from HTML"""
        code_blocks = []

        # Find all code/pre tags
        for tag in soup.find_all(['pre', 'code']):
            code_text = tag.get_text(strip=True)
            if len(code_text) > 10:  # Skip trivial snippets
                code_blocks.append(code_text)

        # Deduplicate (nested tags)
        unique_blocks = []
        for block in code_blocks:
            if not any(block in existing for existing in unique_blocks):
                unique_blocks.append(block)

        return unique_blocks[:5]  # Keep top 5 code blocks

    def _split_into_sections(self, element: "Tag") -> List[tuple]:
        """
        Split a BS4 element into (heading, text) sections at h2/h3 boundaries.
        Delegates to html_parser._split_into_sections.
        """
        return _html_split_into_sections(element)

    def extract_sections_with_soup(self, soup: BeautifulSoup, doc_category: str) -> List[tuple]:
        """
        Find the main content element and split it into sections.
        Delegates to html_parser.extract_sections_with_soup.
        """
        return _html_extract_sections_with_soup(soup, doc_category)

    def calculate_quality_score(self, content: str, title: str) -> float:
        """Calculate content quality score (0.0 - 1.0)"""
        if not content or not content.strip():
            return 0.0

        # Count meaningful words (alphanumeric)
        words = re.findall(r'\b\w+\b', content)
        word_count = len(words)

        # Heuristics for quality
        has_title = len(title.strip()) > 0
        has_content = word_count > self.min_word_count
        substantial_content = word_count > self.substantial_word_count

        # Calculate score
        base_score = min(word_count / 200.0, 1.0)  # Normalize by expected length

        # Bonuses
        if has_title:
            base_score += 0.1
        if has_content:
            base_score += 0.1
        if substantial_content:
            base_score += 0.1

        return min(base_score, 1.0)

    def validate_chunk_token_length(self, content: str) -> bool:
        """
        Check that chunk content fits the embedding model's input limit
        (max_seq_length, special tokens included). Returns False if the
        embedder would truncate it.
        """
        if self.tokenizer is None or not self.model_max_seq_length:
            return True  # Can't validate without tokenizer

        try:
            tokens = self.tokenizer.encode(content, add_special_tokens=True, truncation=False)
            return len(tokens) <= self.model_max_seq_length
        except Exception:
            return True  # If encoding fails, assume it's OK

    @staticmethod
    def _class_name_from_memitems(memitems: List[Dict]) -> str:
        """
        The class a page documents, taken from its declared symbols.

        Read from the qualified names ('bool ModelAPI_Feature::execute' ->
        'ModelAPI_Feature') rather than the page title: titles carry a
        project-specific prefix and wording, qualified names do not. The most
        common owner wins, so a stray cross-referenced symbol cannot rename the
        page. Returns '' when no symbol is qualified.
        """
        owners = collections.Counter()
        for item in memitems:
            match = re.search(r'([A-Za-z_]\w*)::~?[A-Za-z_]\w*\s*$', item.get('symbol_name', ''))
            if match:
                owners[match.group(1)] += 1
        return owners.most_common(1)[0][0] if owners else ''

    @staticmethod
    def _citation_base_url(module_info: Dict, doc_category: str) -> str:
        """
        Citation base URL for a module, optionally per doc category.

        `url_for_sources_citation` may be a plain string, used for the whole module,
        or a mapping keyed by doc category. Projects commonly publish the two doc sets
        under different paths — SALOME serves dev docs under /tui/ and user docs under
        /gui/ — and a single URL cited every user page into the dev-doc space.

        A mapping missing the requested category falls back to the other one rather
        than emitting a bare relative URL.
        """
        configured = module_info.get('url_for_sources_citation', '')
        if isinstance(configured, dict):
            if configured.get(doc_category):
                return configured[doc_category]
            return next((v for v in configured.values() if v), '')
        return configured

    def _relative_doc_path(self, filepath: Path, module_name: str, doc_category: str) -> str:
        """
        Page identity within its module: the path relative to the module's doc root.

        Falls back to the bare filename when the module has no registered root or the
        file sits outside it — the case for ad-hoc calls and tests.
        """
        root = self.modules.get(module_name, {}).get(doc_category)
        if root:
            try:
                return filepath.relative_to(root).as_posix()
            except ValueError:
                pass
        return filepath.name

    def process_file(self, filepath, module_name: str, doc_category: str) -> List[DocumentChunk]:
        """Process a single HTML file"""
        filepath = Path(filepath)  # Accept both str and Path
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                soup = BeautifulSoup(f.read(), 'html.parser')
        except Exception as e:
            return []

        # Extract content based on doc type
        if doc_category == 'dev':
            content_dict = self.extract_content_doxygen(soup)
        else:
            content_dict = self.extract_content_sphinx(soup)

        doc_type = self.determine_doc_type(filepath, doc_category)

        # Generate URL and parent doc ID
        module_info = self.MODULE_INFO.get(module_name, {})
        base_url = self._citation_base_url(module_info, doc_category)

        # Path relative to the module's doc root, NOT the bare filename: the user docs
        # nest pages under a plugin directory and reuse names across them, so 31 files
        # shared 11 filenames (SketchPlugin/pointFeature.html vs
        # ConstructionPlugin/pointFeature.html). A bare name collapsed those onto one
        # URL — wrong citations — and onto one section_id prefix, which made dedup
        # discard good chunks, exactly the #88 failure in miniature.
        rel_path = self._relative_doc_path(filepath, module_name, doc_category)
        url = base_url.rstrip('/') + f"/{rel_path}" if base_url else rel_path
        parent_doc_id = base_url

        # Prefix for section_id, and it must identify the PAGE, not the module.
        # parent_doc_id is the module's base_url, which is identical for every file
        # in the module, so using it made chunks on unrelated pages collide whenever
        # they shared an anchor name — in the SHAPER test corpus '#root' alone covered
        # 1288 pages.
        # _rerank_and_expand() dedupes by section_id, so those collisions silently
        # discarded good chunks and starved the result set below top_n_after_rerank.
        # `url` already ends in the filename (falling back to it when no base_url is
        # configured), which makes it unique per page.
        section_prefix = url

        full_text = f"{content_dict['title']}\n\n{content_dict['content']}"

        # Calculate quality score
        quality_score = self.calculate_quality_score(content_dict['content'], content_dict['title'])

        # Filter low-quality content
        if len(full_text.strip()) < 50 or quality_score < self.quality_threshold:
            soup.decompose()  # Free BeautifulSoup memory
            del soup
            return []

        # Add page index entry (once per file, only for quality-passing pages)
        self._page_index_entries.append({
            "filepath": str(filepath),
            "filename": filepath.name,
            "title": get_page_title(str(filepath)),
            "module": module_name,
            "doc_category": doc_category,
        })

        # Extract code blocks
        code_blocks = self.extract_code_blocks(soup)

        # Extract sections/memitems BEFORE freeing BeautifulSoup memory
        use_memitems = doc_category == 'dev' and has_memitems(soup)
        class_summary = ''
        if use_memitems:
            memitems = extract_memitems_with_soup(soup)
            # Page-level view of the class API. The per-symbol chunks below cannot
            # answer "what are the public methods of X" — no single one lists them.
            class_summary = extract_class_summary(
                soup,
                {i['anchor_id'] for i in memitems if i['anchor_id']},
                class_name=self._class_name_from_memitems(memitems),
            )
            # A page whose every memitem is inherited extracts to nothing, since
            # extract_memitems_with_soup skips inherited copies. Fall back to section
            # chunking so the page keeps its class description instead of vanishing.
            if not memitems:
                use_memitems = False
        if not use_memitems:
            sections = self.extract_sections_with_soup(soup, doc_category)

        # Free BeautifulSoup memory immediately
        soup.decompose()
        del soup

        doc_chunks = []
        truncated_chunks = 0
        doc_chunk_counter = 0

        if use_memitems:
            if class_summary:
                # Doxygen's member table omits the class prefix on every row, so the
                # summary text never names the class it describes. Without this header
                # on EACH chunk, neither BM25 nor the embedder can match a question
                # like "methods of ModelAPI_Feature" to it — the token is simply absent.
                summary_header = content_dict['title']
                summary_chunks = self.chunk_text(class_summary)
                for i, chunk_text_content in enumerate(summary_chunks):
                    chunk_text_content = f"{summary_header}\n\n{chunk_text_content}"
                    # Over the limit only the *embedding* is truncated; the full
                    # text is still stored and used by BM25 and the LLM — keep it.
                    if not self.validate_chunk_token_length(chunk_text_content):
                        truncated_chunks += 1
                    doc_chunks.append(DocumentChunk(
                        title=content_dict['title'],
                        content=chunk_text_content,
                        url=url,
                        doc_type=doc_type,
                        hierarchy=content_dict['title'],
                        chunk_id=doc_chunk_counter,
                        module=module_name,
                        doc_category=doc_category,
                        metadata={
                            'total_chunks': len(summary_chunks),
                            'chunk_position': f"{i+1}/{len(summary_chunks)}",
                            'parent_doc_id': parent_doc_id,
                            'section_id': f"{section_prefix}#__summary",
                            'source': f'{self.project_name} {module_name} {doc_category.title()} Documentation',
                            'file': rel_path,
                            'module_description': self.MODULE_INFO.get(module_name, {}).get('description', ''),
                            'quality_score': round(quality_score, 2),
                            'has_code': len(code_blocks) > 0,
                            'code_blocks': code_blocks if code_blocks else [],
                            'symbol_name': '',
                            'anchor_id': '',
                        }
                    ))
                    doc_chunk_counter += 1

            for item in memitems:
                text_to_chunk = f"{item['signature']}\n\n{item['description']}"
                if not text_to_chunk.strip():
                    continue

                prefix = section_prefix
                if item['anchor_id']:
                    section_id = f"{prefix}#{item['anchor_id']}"
                else:
                    symbol = re.sub(r'[^\w]', '_', item['symbol_name'].lower())[:50]
                    section_id = f"{prefix}#{symbol}"
                chunk_url = f"{url}#{item['anchor_id']}" if item['anchor_id'] else url

                text_chunks = self.chunk_text(text_to_chunk)

                for i, chunk_text_content in enumerate(text_chunks):
                    # Over the limit only the *embedding* is truncated; the full
                    # text is still stored and used by BM25 and the LLM — keep it.
                    if not self.validate_chunk_token_length(chunk_text_content):
                        truncated_chunks += 1

                    chunk = DocumentChunk(
                        title=content_dict['title'],
                        content=chunk_text_content,
                        url=chunk_url,
                        doc_type=doc_type,
                        hierarchy=item['symbol_name'],
                        chunk_id=doc_chunk_counter,
                        module=module_name,
                        doc_category=doc_category,
                        metadata={
                            'total_chunks': len(text_chunks),
                            'chunk_position': f"{i+1}/{len(text_chunks)}",
                            'parent_doc_id': parent_doc_id,
                            'section_id': section_id,
                            'source': f'{self.project_name} {module_name} {doc_category.title()} Documentation',
                            'file': rel_path,
                            'module_description': self.MODULE_INFO.get(module_name, {}).get('description', ''),
                            'quality_score': round(quality_score, 2),
                            'has_code': len(code_blocks) > 0,
                            'code_blocks': code_blocks if code_blocks else [],
                            'symbol_name': item['symbol_name'],
                            'anchor_id': item['anchor_id'],
                        }
                    )
                    doc_chunks.append(chunk)
                    doc_chunk_counter += 1
        else:
            for section_heading, section_text in sections:
                if not section_text.strip():
                    continue

                # Prepend doc title when the section has no heading of its own
                if section_heading is None:
                    text_to_chunk = f"{content_dict['title']}\n\n{section_text}"
                else:
                    text_to_chunk = section_text

                # Stable section identifier: page URL + normalised heading, so that two
                # different files with an identically-named section (e.g. "Overview")
                # never share a section_id. See section_prefix above.
                prefix = section_prefix
                raw_id = section_heading if section_heading else 'root'
                normalized = re.sub(r'[^\w]', '_', raw_id.lower())[:50]
                section_id = f"{prefix}#{normalized}"

                text_chunks = self.chunk_text(text_to_chunk)

                for i, chunk_text_content in enumerate(text_chunks):
                    # Over the limit only the *embedding* is truncated; the full
                    # text is still stored and used by BM25 and the LLM — keep it.
                    if not self.validate_chunk_token_length(chunk_text_content):
                        truncated_chunks += 1

                    chunk = DocumentChunk(
                        title=content_dict['title'],
                        content=chunk_text_content,
                        url=url,
                        doc_type=doc_type,
                        hierarchy=section_heading or content_dict['title'],
                        chunk_id=doc_chunk_counter,
                        module=module_name,
                        doc_category=doc_category,
                        metadata={
                            # NOTE: total_chunks and chunk_position are now section-scoped,
                            # not document-scoped. They reflect position within this section,
                            # not the full HTML file. This is a semantic change from the old code.
                            'total_chunks': len(text_chunks),
                            'chunk_position': f"{i+1}/{len(text_chunks)}",
                            'parent_doc_id': parent_doc_id,
                            'section_id': section_id,
                            'source': f'{self.project_name} {module_name} {doc_category.title()} Documentation',
                            'file': rel_path,
                            'module_description': self.MODULE_INFO.get(module_name, {}).get('description', ''),
                            'quality_score': round(quality_score, 2),
                            'has_code': len(code_blocks) > 0,
                            'code_blocks': code_blocks if code_blocks else [],
                        }
                    )
                    doc_chunks.append(chunk)
                    doc_chunk_counter += 1

        if truncated_chunks > 0:
            print(f"    Warning: {truncated_chunks} chunks exceed {self._embedding_model}'s "
                  f"{self.model_max_seq_length}-token input limit in {filepath.name} "
                  f"(embedding sees only the beginning)")

        return doc_chunks

    def process_doc_category_generator(self, module_name: str, doc_path: Path, doc_category: str) -> Iterator[DocumentChunk]:
        """
        Process all files for a specific doc category (dev or user or methodology) - memory efficient version
        Yields chunks as they're created instead of accumulating in memory
        """
        html_files = self.find_html_files(doc_path)

        if not html_files:
            print(f"    Warning: No HTML files found")
            return

        print(f"    Found {len(html_files)} files")

        chunk_count = 0
        for i, filepath in enumerate(html_files, 1):
            chunks = self.process_file(filepath, module_name, doc_category)
            for chunk in chunks:
                yield chunk
                chunk_count += 1

            # Progress and periodic garbage collection
            if i % 100 == 0:
                gc.collect()
                print(f"    Processed {i}/{len(html_files)} files ({chunk_count} chunks so far)")

        print(f"    OK: Extracted {chunk_count} chunks")

    def process_doc_category(self, module_name: str, doc_path: Path, doc_category: str) -> List[DocumentChunk]:
        """Process all files for a specific doc category (dev or user or methodology) - returns list"""
        print(f"  Processing {doc_category} docs...")
        return list(self.process_doc_category_generator(module_name, doc_path, doc_category))

    def process_module(self, module_name: str, module_paths: Dict) -> List[DocumentChunk]:
        """Process all doc categories for a module"""
        print(f"\n{'='*70}")
        print(f"Processing {module_name} - {self.MODULE_INFO.get(module_name, {})}")
        print(f"{'='*70}")

        all_chunks = []

        if 'dev' in module_paths:
            chunks = self.process_doc_category(module_name, module_paths['dev'], 'dev')
            all_chunks.extend(chunks)

        if 'user' in module_paths:
            chunks = self.process_doc_category(module_name, module_paths['user'], 'user')
            all_chunks.extend(chunks)

        if 'methodology' in module_paths:
            chunks = self.process_doc_category(module_name, module_paths['methodology'], 'methodology')
            all_chunks.extend(chunks)

        print(f"Total for {module_name}: {len(all_chunks)} chunks")
        return all_chunks

    def process_all(self) -> List[DocumentChunk]:
        """Process all modules and doc categories"""
        all_chunks = []

        for module_name, module_paths in self.modules.items():
            chunks = self.process_module(module_name, module_paths)
            all_chunks.extend(chunks)

        return all_chunks

    def save_chunks(self, chunks: List[DocumentChunk]):
        """Save chunks to JSON files"""
        # JSONL
        jsonl_file = self.docs_jsonl_path
        with open(jsonl_file, 'w', encoding='utf-8') as f:
            for chunk in chunks:
                f.write(json.dumps(asdict(chunk), ensure_ascii=False) + '\n')
        print(f"\nOK: Saved to {jsonl_file}")

        # JSON
        json_file = self.docs_json_path
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(chunk) for chunk in chunks], f, ensure_ascii=False, indent=2)
        print(f"OK: Saved to {json_file}")

        # Statistics
        stats = {
            'total_chunks': len(chunks),
            'modules': {}
        }

        for module_name in self.modules.keys():
            module_chunks = [c for c in chunks if c.module == module_name]
            dev_chunks = [c for c in module_chunks if c.doc_category == 'dev']
            user_chunks = [c for c in module_chunks if c.doc_category == 'user']
            methodology_chunks = [c for c in module_chunks if c.doc_category == 'methodology']

            stats['modules'][module_name] = {
                'total_chunks': len(module_chunks),
                'dev_chunks': len(dev_chunks),
                'user_chunks': len(user_chunks),
                'methodology_chunks': len(methodology_chunks),
                'description': self.MODULE_INFO.get(module_name, {}).get('description', '')
            }

        stats_file = self.output_dir / 'statistics.json'
        with open(stats_file, 'w', encoding='utf-8') as f:
            json.dump(stats, f, indent=2)
        print(f"OK: Statistics: {stats_file}")

    def create_chromadb(self, chunks: List[DocumentChunk]):
        """Create ChromaDB index - memory efficient version"""
        try:
            import chromadb
            from chromadb.config import Settings
            from chromadb.utils import embedding_functions

            print("\nCreating ChromaDB index...")

            # Build embedding function based on type
            if self._embedding_type == "local":
                embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=self._embedding_model
                )
                print(f"  Using local embeddings: {self._embedding_model}")
            else:
                embedding_function = embedding_functions.OpenAIEmbeddingFunction(
                    api_key=self._embedding_api_key or "dummy",
                    api_base=self._embedding_base_url,
                    model_name=self._embedding_model,
                )
                print(f"  Using API embeddings: {self._embedding_model} @ {self._embedding_base_url}")

            client = chromadb.PersistentClient(
                path=str(self.output_dir / 'chromadb'),
                settings=Settings(anonymized_telemetry=False)
            )

            # Delete existing
            try:
                client.delete_collection(self.collection_name)
            except Exception:
                pass

            # Create collection with explicit embedding and cosine similarity
            collection = client.create_collection(
                name=self.collection_name,
                embedding_function=embedding_function,
                metadata={
                    "description": f"{self.project_name} Documentation",
                    "hnsw:space": "cosine",  # Use cosine similarity
                    # Recorded so the chatbot can refuse a different embedding
                    # model at query time (see DocumentationChatbot._check_embedding_compat)
                    "embedding_model": self._embedding_model,
                    "embedding_type": self._embedding_type,
                }
            )

            # Process in batches WITHOUT creating huge lists in memory
            batch_size = 100
            total_chunks = len(chunks)
            batch_num = 0

            for i in range(0, total_chunks, batch_size):
                batch_chunks = chunks[i:i + batch_size]

                # Build batch data on-the-fly
                batch_docs = []
                batch_metas = []
                batch_ids = []

                for idx, chunk in enumerate(batch_chunks):
                    batch_docs.append(chunk.content)
                    batch_metas.append({
                        'title': chunk.title,
                        'url': chunk.url,
                        'doc_type': chunk.doc_type,
                        'hierarchy': chunk.hierarchy,
                        'chunk_id': chunk.chunk_id,
                        'module': chunk.module,
                        'doc_category': chunk.doc_category,
                        'parent_doc_id': chunk.metadata.get('parent_doc_id', ''),
                        'chunk_position': chunk.metadata.get('chunk_position', ''),
                        'quality_score': chunk.metadata.get('quality_score', 0.0),
                        'has_code': chunk.metadata.get('has_code', False),
                        'section_id': chunk.metadata.get('section_id', ''),
                    })
                    batch_ids.append(f"{i + idx:06d}")

                # Add batch to collection
                collection.add(
                    documents=batch_docs,
                    metadatas=batch_metas,
                    ids=batch_ids
                )

                batch_num += 1
                print(f"  Batch {batch_num}/{(total_chunks + batch_size - 1) // batch_size}")

                # Clear batch data and collect garbage
                del batch_docs, batch_metas, batch_ids, batch_chunks
                gc.collect()

            print(f"OK: ChromaDB created with {total_chunks} chunks")

        except ImportError:
            print("\nWarning: ChromaDB not installed: pip install chromadb")
        except Exception as e:
            print(f"\nWarning: ChromaDB error: {e}")


def main():
    import sys, argparse
    parser = argparse.ArgumentParser(
        description="Process HTML documentation (Sphinx/Doxygen) into a ChromaDB vector database",
        epilog="""
Examples:
  python process_docs.py --config config.json
  python process_docs.py --config config.json --output ./my_output
        """
    )
    parser.add_argument("--config", default=None,
                        help="Path to JSON config file (default: config.json in current directory)")
    parser.add_argument("--output", help="Override output directory from config")
    args = parser.parse_args()

    config_path = args.config or "config.json"

    print("=" * 70)
    print("Documentation Processor")
    print("=" * 70)

    try:
        processor = DocumentationProcessor.from_config_file(config_path)
    except FileNotFoundError:
        if args.config:
            print(f"Config file not found: {config_path}")
        else:
            print("No config file found. Create config.json or pass --config <path>.")
        sys.exit(1)
    except json.JSONDecodeError as e:
        print(f"Invalid JSON in config file: {e}")
        sys.exit(1)

    if args.output:
        processor.output_dir = Path(args.output)
        processor.output_dir.mkdir(parents=True, exist_ok=True)

    if not processor.modules:
        print("Error: No modules defined in config. Add at least one module with dev_path, user_path, or methodology_path.")
        sys.exit(1)

    print(f"Project: {processor.project_name}")
    print(f"Modules: {', '.join(processor.modules.keys())}")
    print(f"Output:  {processor.output_dir}")

    chunks = processor.process_all()
    if not chunks:
        print("Error: No content extracted")
        sys.exit(1)

    print(f"\nTotal: {len(chunks)} chunks extracted")
    processor.save_chunks(chunks)
    processor.create_chromadb(chunks)

    from html_parser import save_page_index
    output_dir = processor.output_dir
    index_path = output_dir / "page_index.json"
    save_page_index(processor._page_index_entries, str(index_path))
    print(f"Page index saved: {index_path} ({len(processor._page_index_entries)} pages)")

    print(f"\nOK: Done. ChromaDB at {processor.output_dir}/chromadb")
    print("=" * 70)


if __name__ == "__main__":
    main()
