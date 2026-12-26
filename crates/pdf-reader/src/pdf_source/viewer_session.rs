//! The parsed state of one viewer document, kept between its requests.
//!
//! Every viewer read goes through a `ViewerSourceSession`. A stateless
//! request opens one and drops it; `ReaderRequestRunner` / `FileRequestRunner`
//! keeps one per open document (host session ID), so later pages reuse what
//! earlier pages read: the cross-reference index of each header mode, a
//! byte-range cache, the decoded object streams, and (for encrypted PDFs under
//! `ViewerEncryptionPolicy::DecryptBounded`) the decrypted plaintext buffer.
//!
//! Everything kept derives from the source bytes alone (plus the verified
//! decryption password, if any). The host owns the session's lifetime and
//! closes it when the file's identity changes.
use crate::decrypt::decrypt_source_to_vec;
#[cfg(not(target_family = "wasm"))]
use crate::pdf_source::SOURCE_PDF_OPEN_COUNT;
use crate::pdf_source::{
    ByteSource, ObjectHeaders, RangeCacheSource, Reader, SharedObjectStreams, XrefEntry, XrefIndex,
    XrefView,
};
use crate::types::{domain_error, Result};
use evb_pdf_wasm_support::NativeErrorCode;
use lopdf::{Object, ObjectId};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{self, Write};
use std::rc::Rc;

const MAX_CACHED_PAGE_TREE_OBJECTS: usize = 512;
const MAX_CACHED_PAGE_TREE_NODES: usize = 4_096;
const MAX_CACHED_PAGE_TREE_KID_REFS: usize = 524_288;
const MAX_CACHED_PAGE_BRANCHES: usize = 4_096;

/// Compact cached `/Pages` internal node: stores child references as 8-byte
/// `ObjectId`s behind an `Rc` instead of cloning a `lopdf::Object::Array`
/// (`/Kids`) into every per-page `lopdf::Document`.
#[derive(Clone)]
pub(super) struct CachedPagesNode {
    pub(super) resolved_id: ObjectId,
    pub(super) declared_count: u64,
    pub(super) kids: Rc<Vec<ObjectId>>,
    pub(super) count_matches_kids: bool,
}

/// Clones a `/Pages` ancestor dictionary without its `/Kids` array so
/// downstream inherited-attribute lookups (`/MediaBox`, `/CropBox`, `/Rotate`,
/// `/UserUnit`, `/Resources`, `/Parent`, `/Type`) never pay O(N_pages) clone
/// cost on large flat page trees.
fn clone_dict_without_kids(dict: &lopdf::Dictionary) -> lopdf::Dictionary {
    let mut out = lopdf::Dictionary::new();
    for (key, value) in dict.iter() {
        if key.as_slice() != b"Kids" {
            out.set(key.clone(), value.clone());
        }
    }
    out
}

/// Bounded session-scoped cache of parsed `/Catalog`, `/Pages` tree nodes, and
/// verified `page_number -> (page_id, raw_ancestors)` branches so large
/// documents resolve pages in O(depth) without cloning `/Kids` on every page.
#[derive(Default)]
pub struct PageTreeCache {
    /// Cached `/Catalog`, alias refs, and `/Pages` ancestor dictionaries with
    /// `/Kids` stripped (never page content, images, or large `/Kids` arrays).
    pub(super) inherited_objects: HashMap<ObjectId, Object>,
    /// Validated `(root_id, root_pages_id, page_count)` once observed.
    pub(super) root_info: Option<(ObjectId, ObjectId, u32)>,
    /// Compact parsed `/Pages` nodes keyed by raw `node_id`.
    pub(super) pages_nodes: HashMap<ObjectId, CachedPagesNode>,
    /// Total cached kid `ObjectId`s across `pages_nodes` (bounds memory).
    pub(super) total_cached_kid_refs: usize,
    /// Lazily populated child counts for nested `/Pages` nodes (`!count_matches_kids`).
    pub(super) nested_kid_counts: HashMap<ObjectId, Vec<Option<u64>>>,
    /// Verified `(verified_page_id, raw_ancestors)` per 1-based page number.
    pub(super) branches: HashMap<u32, (ObjectId, Vec<ObjectId>)>,
}

impl PageTreeCache {
    pub(super) fn get_branch(&self, page_number: u32) -> Option<(ObjectId, Vec<ObjectId>)> {
        self.branches.get(&page_number).cloned()
    }

    pub(super) fn seed_object_chain(
        &self,
        target: &mut lopdf::Document,
        start_id: ObjectId,
        branch_child: Option<ObjectId>,
    ) {
        let mut current = start_id;
        for _ in 0..crate::types::PDF_REFERENCE_LIMIT {
            let Some(obj) = self.inherited_objects.get(&current) else {
                break;
            };
            let next = match obj {
                Object::Reference(next_id) => Some(*next_id),
                _ => None,
            };
            target
                .objects
                .entry(current)
                .or_insert_with(|| match (obj, branch_child) {
                    (Object::Dictionary(dict), Some(child_id)) => {
                        let mut cloned = dict.clone();
                        cloned.set("Kids", Object::Array(vec![Object::Reference(child_id)]));
                        Object::Dictionary(cloned)
                    }
                    _ => obj.clone(),
                });
            match next {
                Some(next_id) if next_id != current => current = next_id,
                _ => break,
            }
        }
    }

    pub(super) fn seed_branch_objects(
        &self,
        target: &mut lopdf::Document,
        ancestors: &[ObjectId],
        page_id: ObjectId,
    ) {
        if let Ok(root_id) = target.trailer.get(b"Root").and_then(Object::as_reference) {
            self.seed_object_chain(target, root_id, None);
        }
        for (i, &ancestor_id) in ancestors.iter().enumerate() {
            let child_id = ancestors.get(i + 1).copied().unwrap_or(page_id);
            self.seed_object_chain(target, ancestor_id, Some(child_id));
        }
    }

    pub(super) fn record_branch_only(
        &mut self,
        page_number: u32,
        page_id: ObjectId,
        ancestors: &[ObjectId],
    ) {
        if self.branches.len() < MAX_CACHED_PAGE_BRANCHES {
            self.branches
                .insert(page_number, (page_id, ancestors.to_vec()));
        }
    }

    pub(super) fn record_pages_node(
        &mut self,
        raw_id: ObjectId,
        resolved_id: ObjectId,
        declared_count: u64,
        kids: Vec<ObjectId>,
        doc: &lopdf::Document,
    ) -> CachedPagesNode {
        self.record_inherited_chain(raw_id, doc, true);
        if let Some(existing) = self.pages_nodes.get(&raw_id) {
            return existing.clone();
        }
        let count_matches_kids = declared_count == u64::try_from(kids.len()).unwrap_or(u64::MAX);
        let kid_len = kids.len();
        let node = CachedPagesNode {
            resolved_id,
            declared_count,
            kids: Rc::new(kids),
            count_matches_kids,
        };
        if self.pages_nodes.len() < MAX_CACHED_PAGE_TREE_NODES
            && self
                .total_cached_kid_refs
                .checked_add(kid_len)
                .is_some_and(|total| total <= MAX_CACHED_PAGE_TREE_KID_REFS)
        {
            self.total_cached_kid_refs += kid_len;
            if !count_matches_kids {
                self.nested_kid_counts
                    .entry(raw_id)
                    .or_insert_with(|| vec![None; kid_len]);
            }
            self.pages_nodes.insert(raw_id, node.clone());
        }
        node
    }

    pub(super) fn record_branch(
        &mut self,
        page_number: u32,
        page_id: ObjectId,
        ancestors: &[ObjectId],
        page_count: u32,
        doc: &lopdf::Document,
    ) {
        self.record_branch_only(page_number, page_id, ancestors);
        if let Ok(root_id) = doc.trailer.get(b"Root").and_then(Object::as_reference) {
            self.record_inherited_chain(root_id, doc, false);
            if self.root_info.is_none() {
                if let Some(&root_pages_id) = ancestors.first() {
                    self.root_info = Some((root_id, root_pages_id, page_count));
                }
            }
        }
        for &ancestor_id in ancestors {
            self.record_inherited_chain(ancestor_id, doc, true);
            if !self.pages_nodes.contains_key(&ancestor_id)
                && self.pages_nodes.len() < MAX_CACHED_PAGE_TREE_NODES
            {
                if let Some((resolved_id, dict)) = Self::resolve_dict_in_doc(doc, ancestor_id) {
                    if let (Some(declared_count), Some(kids)) = (
                        Self::extract_declared_count(doc, dict),
                        Self::extract_direct_kid_refs(doc, dict),
                    ) {
                        let _ = self.record_pages_node(
                            ancestor_id,
                            resolved_id,
                            declared_count,
                            kids,
                            doc,
                        );
                    }
                }
            }
        }
    }

    fn resolve_dict_in_doc(
        doc: &lopdf::Document,
        start_id: ObjectId,
    ) -> Option<(ObjectId, &lopdf::Dictionary)> {
        let mut current = start_id;
        for _ in 0..crate::types::PDF_REFERENCE_LIMIT {
            match doc.objects.get(&current)? {
                Object::Reference(next) if *next != current => current = *next,
                Object::Dictionary(dict) => return Some((current, dict)),
                _ => return None,
            }
        }
        None
    }

    fn extract_declared_count(doc: &lopdf::Document, dict: &lopdf::Dictionary) -> Option<u64> {
        let mut obj = dict.get(b"Count").ok()?;
        for _ in 0..crate::types::PDF_REFERENCE_LIMIT {
            match obj {
                Object::Reference(id) => obj = doc.objects.get(id)?,
                Object::Integer(n) if *n >= 0 => return u64::try_from(*n).ok(),
                _ => return None,
            }
        }
        None
    }

    fn extract_direct_kid_refs(
        doc: &lopdf::Document,
        dict: &lopdf::Dictionary,
    ) -> Option<Vec<ObjectId>> {
        let mut obj = dict.get(b"Kids").ok()?;
        for _ in 0..crate::types::PDF_REFERENCE_LIMIT {
            match obj {
                Object::Reference(id) => obj = doc.objects.get(id)?,
                Object::Array(items) => {
                    let mut kids = Vec::with_capacity(items.len());
                    for item in items {
                        let Object::Reference(kid_id) = item else {
                            return None;
                        };
                        kids.push(*kid_id);
                    }
                    return Some(kids);
                }
                _ => return None,
            }
        }
        None
    }

    pub(super) fn record_inherited_chain(
        &mut self,
        start_id: ObjectId,
        doc: &lopdf::Document,
        strip_kids: bool,
    ) {
        let mut current = start_id;
        for _ in 0..crate::types::PDF_REFERENCE_LIMIT {
            if self.inherited_objects.len() >= MAX_CACHED_PAGE_TREE_OBJECTS * 2 {
                return;
            }
            let Some(obj) = doc.objects.get(&current) else {
                return;
            };
            match obj {
                Object::Reference(next_id) => {
                    self.inherited_objects
                        .entry(current)
                        .or_insert_with(|| Object::Reference(*next_id));
                    if *next_id == current {
                        return;
                    }
                    current = *next_id;
                }
                Object::Dictionary(dict) => {
                    self.inherited_objects.entry(current).or_insert_with(|| {
                        if strip_kids && dict.has(b"Kids") {
                            Object::Dictionary(clone_dict_without_kids(dict))
                        } else {
                            Object::Dictionary(dict.clone())
                        }
                    });
                    return;
                }
                Object::Stream(_) => return,
                other => {
                    self.inherited_objects
                        .entry(current)
                        .or_insert_with(|| other.clone());
                    return;
                }
            }
        }
    }
}

pub type SharedPageTreeCache = Rc<RefCell<PageTreeCache>>;

/// The decoded object streams a session keeps, against one request's 32 MiB.
const SESSION_OBJECT_STREAM_CACHE_BYTES: usize = 8 * 1024 * 1024;

/// How a `ViewerSourceSession` handles PDFs with a non-null `/Encrypt` trailer
/// entry.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum ViewerEncryptionPolicy {
    /// Rejects encrypted PDFs with `NativeErrorCode::Encrypted` (preserving
    /// existing `evb-pdf-page-ops.wasm` op 54/55 behavior).
    #[default]
    RefuseEncrypted,
    /// Decrypts ISO 32000-1/2 encrypted PDFs within `MAX_ENCODED_PDF_BYTES`
    /// using the supplied password (or `""` for owner-locked PDFs), after L-02
    /// crypt-filter preflight.
    DecryptBounded,
}

/// Active byte source backing a `ViewerSourceSession`: either the live
/// range-cached host source (plaintext zero-overhead path) or an in-memory
/// decrypted plaintext PDF buffer.
pub enum SessionBytes<'a, S> {
    Range(&'a RangeCacheSource<S>),
    Decrypted(&'a [u8]),
}

impl<S: ByteSource> ByteSource for SessionBytes<'_, S> {
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
        match self {
            Self::Range(source) => source.read_at(offset, buffer),
            Self::Decrypted(bytes) => bytes.read_at(offset, buffer),
        }
    }

    fn copy_range(&self, offset: u64, len: u64, output: &mut impl Write) -> io::Result<()> {
        match self {
            Self::Range(source) => source.copy_range(offset, len, output),
            Self::Decrypted(bytes) => bytes.copy_range(offset, len, output),
        }
    }

    fn cached_prefix(&self, offset: u64, max_len: usize) -> Option<Vec<u8>> {
        match self {
            Self::Range(source) => source.cached_prefix(offset, max_len),
            Self::Decrypted(_) => None,
        }
    }

    fn caches_reads(&self) -> bool {
        matches!(self, Self::Range(_))
    }

    fn read_cached_into(&self, offset: u64, dst: &mut [u8]) -> bool {
        match self {
            Self::Range(source) => source.read_cached_into(offset, dst),
            Self::Decrypted(_) => false,
        }
    }
}

/// A session holds at most `SESSION_RANGE_CACHE_MAX_BYTES` (2 MiB) of source
/// bytes, `SESSION_OBJECT_STREAM_CACHE_BYTES` (8 MiB) of decoded object
/// streams and two cross-reference indexes, which the xref admission policy
/// bounds. When an encrypted PDF is opened with `DecryptBounded`, it also
/// retains the decrypted plaintext PDF bytes for the lifetime of the session.
pub struct ViewerSourceSession<S> {
    pub source: RangeCacheSource<S>,
    pub len: u64,
    pub indexes: ViewerIndexes,
    encryption_policy: ViewerEncryptionPolicy,
    decrypted: Option<Vec<u8>>,
    decrypted_indexes: Option<ViewerIndexes>,
    was_encrypted: bool,
}

impl<S: ByteSource> ViewerSourceSession<S> {
    /// A session for one request (plaintext-only; refuses encrypted PDFs).
    pub fn request(source: S, len: u64) -> Result<Self> {
        Self::open_with_policy(
            RangeCacheSource::new(source),
            len,
            ViewerEncryptionPolicy::RefuseEncrypted,
        )
    }

    /// A session for one request with bounded decryption enabled.
    pub fn request_decrypting(source: S, len: u64) -> Result<Self> {
        Self::open_with_policy(
            RangeCacheSource::new(source),
            len,
            ViewerEncryptionPolicy::DecryptBounded,
        )
    }

    /// A session the request runner keeps between the requests of one source
    /// (plaintext-only; refuses encrypted PDFs).
    pub fn persistent(source: S, len: u64) -> Result<Self> {
        Self::open_with_policy(
            RangeCacheSource::for_session(source),
            len,
            ViewerEncryptionPolicy::RefuseEncrypted,
        )
    }

    /// A persistent session with bounded decryption enabled (used by
    /// `evb-pdf-reader.wasm`).
    pub fn persistent_decrypting(source: S, len: u64) -> Result<Self> {
        Self::open_with_policy(
            RangeCacheSource::for_session(source),
            len,
            ViewerEncryptionPolicy::DecryptBounded,
        )
    }

    /// Opt in to bounded native viewer replies. File data and query JSON
    /// cannot select this policy. New sessions use the browser limits.
    #[cfg(not(any(target_family = "wasm", target_os = "android")))]
    pub fn use_desktop_limits(&mut self) {
        self.indexes.limits = crate::viewer_text::Limits::DESKTOP;
        if let Some(indexes) = &mut self.decrypted_indexes {
            indexes.limits = self.indexes.limits;
        }
    }

    /// Retention must not change which streams a read parses eagerly.
    pub fn finish_request(&mut self) {
        self.indexes
            .object_streams
            .borrow_mut()
            .trim_to(SESSION_OBJECT_STREAM_CACHE_BYTES);
        if let Some(indexes) = &mut self.decrypted_indexes {
            indexes
                .object_streams
                .borrow_mut()
                .trim_to(SESSION_OBJECT_STREAM_CACHE_BYTES);
        }
    }

    fn open_with_policy(
        source: RangeCacheSource<S>,
        len: u64,
        encryption_policy: ViewerEncryptionPolicy,
    ) -> Result<Self> {
        #[cfg(not(target_family = "wasm"))]
        SOURCE_PDF_OPEN_COUNT.with(|count| count.set(count.get().saturating_add(1)));
        let indexes = ViewerIndexes::new(&source, len)?;
        Ok(Self {
            source,
            len,
            indexes,
            encryption_policy,
            decrypted: None,
            decrypted_indexes: None,
            was_encrypted: false,
        })
    }

    pub fn source_len(&self) -> u64 {
        self.len
    }

    pub fn was_encrypted(&self) -> bool {
        self.was_encrypted
    }

    /// Ensures the active backing is ready for reading under `headers`.
    ///
    /// For plaintext PDFs (no `/Encrypt` or `/Encrypt null`), this builds only
    /// the sparse xref index and keeps full range-backed reading with zero
    /// full-file allocation. For encrypted PDFs under `DecryptBounded`, this
    /// decrypts the file once (verifying L-02 crypt filters and `password`)
    /// and caches the decrypted plaintext buffer + indexes on the session.
    pub fn prepare_backing(
        &mut self,
        headers: ObjectHeaders,
        password: Option<&str>,
    ) -> Result<()> {
        if self.decrypted.is_some() {
            return Ok(());
        }
        match self.indexes.ensure(&self.source, self.len, headers) {
            Ok(()) => Ok(()),
            Err(error)
                if self.encryption_policy == ViewerEncryptionPolicy::DecryptBounded
                    && error
                        .downcast_ref::<evb_pdf_wasm_support::NativeError>()
                        .is_some_and(|native| native.code == NativeErrorCode::Encrypted) =>
            {
                let Some(plaintext) = decrypt_source_to_vec(&self.source, self.len, password)?
                else {
                    return Err(error);
                };
                let mut decrypted_indexes =
                    ViewerIndexes::new(plaintext.as_slice(), plaintext.len() as u64)?;
                decrypted_indexes.limits = self.indexes.limits;
                self.decrypted = Some(plaintext);
                self.decrypted_indexes = Some(decrypted_indexes);
                self.was_encrypted = true;
                Ok(())
            }
            Err(error) => Err(error),
        }
    }

    /// Returns the active byte source, length, and mutable `ViewerIndexes`
    /// after `prepare_backing` has run.
    pub fn active_backing(&mut self) -> (SessionBytes<'_, S>, u64, &mut ViewerIndexes) {
        if let (Some(bytes), Some(indexes)) = (&self.decrypted, &mut self.decrypted_indexes) {
            (
                SessionBytes::Decrypted(bytes.as_slice()),
                bytes.len() as u64,
                indexes,
            )
        } else {
            (
                SessionBytes::Range(&self.source),
                self.len,
                &mut self.indexes,
            )
        }
    }

    /// Consumes the session into an owned byte source + length + indexes for
    /// single-request page loaders.
    pub(super) fn into_active_parts(self) -> (SessionOwnedBytes<S>, u64, ViewerIndexes) {
        if let (Some(bytes), Some(indexes)) = (self.decrypted, self.decrypted_indexes) {
            let len = bytes.len() as u64;
            (SessionOwnedBytes::Decrypted(bytes), len, indexes)
        } else {
            (
                SessionOwnedBytes::Range(self.source),
                self.len,
                self.indexes,
            )
        }
    }
}

/// Owned byte source variant returned when a `ViewerSourceSession` is consumed.
pub enum SessionOwnedBytes<S> {
    Range(RangeCacheSource<S>),
    Decrypted(Vec<u8>),
}

impl<S: ByteSource> ByteSource for SessionOwnedBytes<S> {
    fn read_at(&self, offset: u64, buffer: &mut [u8]) -> io::Result<()> {
        match self {
            Self::Range(source) => source.read_at(offset, buffer),
            Self::Decrypted(bytes) => bytes.as_slice().read_at(offset, buffer),
        }
    }

    fn copy_range(&self, offset: u64, len: u64, output: &mut impl Write) -> io::Result<()> {
        match self {
            Self::Range(source) => source.copy_range(offset, len, output),
            Self::Decrypted(bytes) => bytes.as_slice().copy_range(offset, len, output),
        }
    }

    fn cached_prefix(&self, offset: u64, max_len: usize) -> Option<Vec<u8>> {
        match self {
            Self::Range(source) => source.cached_prefix(offset, max_len),
            Self::Decrypted(_) => None,
        }
    }

    fn caches_reads(&self) -> bool {
        matches!(self, Self::Range(_))
    }

    fn read_cached_into(&self, offset: u64, dst: &mut [u8]) -> bool {
        match self {
            Self::Range(source) => source.read_cached_into(offset, dst),
            Self::Decrypted(_) => false,
        }
    }
}

/// A source's cross-reference index for each header mode, built on first use,
/// and the decoded object streams its loaders share.
pub struct ViewerIndexes {
    pub(super) limits: crate::viewer_text::Limits,
    base: u64,
    version: String,
    viewer: Option<XrefIndex>,
    standard: Option<XrefIndex>,
    object_streams: SharedObjectStreams,
    page_tree: SharedPageTreeCache,
    text_fonts: crate::viewer_text::SharedTextFontCache,
}

impl ViewerIndexes {
    /// No index yet, for the source whose header `bytes` begins with.
    pub fn new<B: ByteSource + ?Sized>(bytes: &B, len: u64) -> Result<Self> {
        let reader = Reader::new(bytes, len)?;
        Ok(Self {
            base: reader.base,
            version: reader.version,
            viewer: None,
            standard: None,
            object_streams: SharedObjectStreams::default(),
            page_tree: SharedPageTreeCache::default(),
            text_fonts: crate::viewer_text::SharedTextFontCache::default(),
            limits: crate::viewer_text::Limits::PRODUCTION,
        })
    }

    /// Returns the session's shared page-tree branch cache.
    pub(super) fn page_tree_cache(&self) -> SharedPageTreeCache {
        self.page_tree.clone()
    }

    /// Returns the session's bounded text-font cache.
    pub(super) fn text_font_cache(&self) -> crate::viewer_text::SharedTextFontCache {
        self.text_fonts.clone()
    }

    /// The distance to the next indexed object is a cost hint only. It can
    /// include padding, and cannot replace reading a stream's actual Length.
    pub(super) fn viewer_object_span(&self, id: ObjectId) -> Option<u64> {
        let index = self.viewer.as_ref()?;
        let XrefEntry::Offset { offset, generation } = index.entry(id.0)? else {
            return None;
        };
        if generation != id.1 {
            return None;
        }
        index.next_offset(offset)?.checked_sub(offset)
    }

    /// Builds `headers`' index from `bytes` unless it is built.
    pub fn ensure<B: ByteSource + ?Sized>(
        &mut self,
        bytes: &B,
        len: u64,
        headers: ObjectHeaders,
    ) -> Result<()> {
        self.reader(bytes, len, headers).map(drop)
    }

    /// A reader of `bytes` through `headers`' index, with the shared object
    /// streams for its loader. Encrypted sources are refused here; callers
    /// supporting bounded decryption intercept `NativeErrorCode::Encrypted`
    /// in `ViewerSourceSession::prepare_backing`.
    pub fn reader<'s, B: ByteSource + ?Sized>(
        &'s mut self,
        bytes: &'s B,
        len: u64,
        headers: ObjectHeaders,
    ) -> Result<(Reader<'s, B>, &'s XrefIndex, SharedObjectStreams)> {
        let reader = Reader {
            bytes,
            len,
            base: self.base,
            version: self.version.clone(),
            strict: false,
            append: false,
            conformance: false,
            track_reals: false,
            object_headers: headers,
        };
        let slot = match headers {
            ObjectHeaders::Viewer => &mut self.viewer,
            ObjectHeaders::Standard => &mut self.standard,
        };
        if slot.is_none() {
            let index = reader.index()?;
            if index
                .trailer
                .get(b"Encrypt")
                .is_ok_and(|value| !matches!(value, Object::Null))
            {
                return Err(domain_error(
                    NativeErrorCode::Encrypted,
                    "Range-backed viewer reads require decrypted input",
                ));
            }
            *slot = Some(index);
        }
        let index = slot.as_ref().expect("index built above");
        Ok((reader, index, self.object_streams.clone()))
    }
}
