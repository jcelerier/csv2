
#pragma once
#include <cstring>
#if __has_include("sys/mman.h") || __has_include(<sys/mman.h>) || __has_include("windows.h") || __has_include(<windows.h>)
#define __CSV2_HAS_MMAN_H__ 1
#include <csv2/mio.hpp>
#endif
#include <csv2/parameters.hpp>
#include <istream>
#include <string>
#if ((defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || __cplusplus >= 201703L)
	#include <string_view>
#endif

// Optional SIMD acceleration for scanning cell content. Falls back to a plain
// scalar loop on any platform/compiler where neither intrinsic set is
// available, so this is always correct, just not always vectorized.
#if defined(__SSE2__) || defined(_M_X64) || defined(_M_AMD64) || \
    (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#define __CSV2_HAS_SSE2__ 1
#include <emmintrin.h>
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#define __CSV2_HAS_NEON__ 1
#include <arm_neon.h>
#endif

#if defined(__GNUC__) || defined(__clang__)
#define __CSV2_FORCE_INLINE__ inline __attribute__((always_inline))
#elif defined(_MSC_VER)
#define __CSV2_FORCE_INLINE__ __forceinline
#else
#define __CSV2_FORCE_INLINE__ inline
#endif

namespace csv2 {
namespace detail {

inline int count_trailing_zeros(unsigned int x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctz(x);
#elif defined(_MSC_VER)
  unsigned long index;
  _BitScanForward(&index, x);
  return static_cast<int>(index);
#else
  int n = 0;
  while (!(x & 1u)) {
    x >>= 1;
    ++n;
  }
  return n;
#endif
}

inline int count_trailing_zeros(unsigned long long x) {
#if defined(__GNUC__) || defined(__clang__)
  return __builtin_ctzll(x);
#elif defined(_MSC_VER)
  unsigned long index;
  _BitScanForward64(&index, x);
  return static_cast<int>(index);
#else
  int n = 0;
  while (!(x & 1ull)) {
    x >>= 1;
    ++n;
  }
  return n;
#endif
}

// Returns the index (relative to buffer) of the first occurrence of `a` or
// `b` within buffer[start, end), or `end` if neither appears. Scans 16 bytes
// at a time with SSE2/NEON where available, otherwise falls back to a plain
// byte-by-byte scan. Short spans (below one SIMD chunk, e.g. typical quoted
// fields) skip vector setup entirely since it wouldn't pay for itself.
__CSV2_FORCE_INLINE__ size_t find_first_of_two(const char *buffer, size_t start, size_t end,
                                                char a, char b) {
  size_t i = start;
#if defined(__CSV2_HAS_SSE2__) || defined(__CSV2_HAS_NEON__)
  if (end - start >= 16) {
#endif
#if defined(__CSV2_HAS_SSE2__)
  const __m128i va = _mm_set1_epi8(a);
  const __m128i vb = _mm_set1_epi8(b);
  for (; i + 16 <= end; i += 16) {
    const __m128i chunk = _mm_loadu_si128(reinterpret_cast<const __m128i *>(buffer + i));
    const __m128i hit = _mm_or_si128(_mm_cmpeq_epi8(chunk, va), _mm_cmpeq_epi8(chunk, vb));
    const int mask = _mm_movemask_epi8(hit);
    if (mask)
      return i + static_cast<size_t>(count_trailing_zeros(static_cast<unsigned int>(mask)));
  }
#elif defined(__CSV2_HAS_NEON__)
  const uint8x16_t va = vdupq_n_u8(static_cast<uint8_t>(a));
  const uint8x16_t vb = vdupq_n_u8(static_cast<uint8_t>(b));
  for (; i + 16 <= end; i += 16) {
    const uint8x16_t chunk = vld1q_u8(reinterpret_cast<const uint8_t *>(buffer + i));
    const uint8x16_t hit = vorrq_u8(vceqq_u8(chunk, va), vceqq_u8(chunk, vb));
    const uint64_t lo = vgetq_lane_u64(vreinterpretq_u64_u8(hit), 0);
    const uint64_t hi = vgetq_lane_u64(vreinterpretq_u64_u8(hit), 1);
    if (lo)
      return i + (static_cast<size_t>(count_trailing_zeros(static_cast<unsigned long long>(lo))) >> 3);
    if (hi)
      return i + 8 + (static_cast<size_t>(count_trailing_zeros(static_cast<unsigned long long>(hi))) >> 3);
  }
#endif
#if defined(__CSV2_HAS_SSE2__) || defined(__CSV2_HAS_NEON__)
  }
#endif
  for (; i < end; i++) {
    if (buffer[i] == a || buffer[i] == b)
      return i;
  }
  return end;
}

// Quote handling follows RFC 4180's field-start rule, the same way in the row
// scanner (find_unquoted_newline) and in the cell iterator:
//
// - A quote opens a quoted field only as the first character of a field: at
//   the start of a row or right after a delimiter. Spaces and tabs (unless one
//   of them is the delimiter) may precede it, for files written as
//   `1, "a,b"`; the trim policy then decides whether they are kept.
// - Inside a quoted field, "" is an escaped quote, and delimiters and
//   newlines are ordinary content: a quoted field may span several lines.
// - Any other quote closes the quoted field. RFC 4180 requires a delimiter,
//   a line break or the end of the buffer after it. If something else
//   follows (malformed input such as `"a"b,c`), that text up to the next
//   delimiter or line break stays in the same cell, as ordinary content.
// - A quote anywhere else, e.g. `x"y` or the text after a closing quote, is
//   an ordinary character. It never opens a quoted field, so a stray quote
//   cannot make a cell run past the end of its line.

// Returns true if the quote at `pos` starts a field of the row that begins
// at `row_start`, i.e. only spaces or tabs separate it from the row start or
// from the preceding delimiter.
__CSV2_FORCE_INLINE__ bool is_field_start(const char *buffer, size_t row_start, size_t pos,
                                          char delim) {
  while (pos > row_start) {
    const char c = buffer[pos - 1];
    if (c == delim)
      return true;
    if (c != ' ' && c != '\t')
      return false;
    --pos;
  }
  return true;
}

inline size_t find_newline(const char *buffer, size_t start, size_t end) {
  const void *ptr = memchr(buffer + start, '\n', end - start);
  return ptr ? static_cast<size_t>(static_cast<const char *>(ptr) - buffer) : end;
}

#if defined(__CSV2_HAS_SSE2__) ||                                                         \
    (defined(__CSV2_HAS_NEON__) && (defined(__aarch64__) || defined(_M_ARM64)))
#define __CSV2_HAS_BLOCK_MASKS__ 1
// Bit masks of the quotes, delimiters and line feeds among the 64 bytes at
// `p`: byte k is bit k.
struct block_masks {
  unsigned long long quote, delim, lf;

  __CSV2_FORCE_INLINE__ block_masks(const char *p, char q, char d) {
#if defined(__CSV2_HAS_SSE2__)
    const __m128i vq = _mm_set1_epi8(q), vd = _mm_set1_epi8(d), vl = _mm_set1_epi8('\n');
    quote = delim = lf = 0;
    for (int k = 0; k < 4; ++k) {
      const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16 * k));
      const int shift = 16 * k;
      quote |= to_mask(_mm_cmpeq_epi8(c, vq)) << shift;
      delim |= to_mask(_mm_cmpeq_epi8(c, vd)) << shift;
      lf |= to_mask(_mm_cmpeq_epi8(c, vl)) << shift;
    }
  }

  // The spaces and tabs among the 64 bytes at `p`.
  static __CSV2_FORCE_INLINE__ unsigned long long blanks(const char *p) {
    const __m128i vs = _mm_set1_epi8(' '), vt = _mm_set1_epi8('\t');
    unsigned long long blank = 0;
    for (int k = 0; k < 4; ++k) {
      const __m128i c = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + 16 * k));
      blank |= to_mask(_mm_or_si128(_mm_cmpeq_epi8(c, vs), _mm_cmpeq_epi8(c, vt))) << (16 * k);
    }
    return blank;
  }

  static __CSV2_FORCE_INLINE__ unsigned long long to_mask(__m128i eq) {
    return static_cast<unsigned int>(_mm_movemask_epi8(eq));
  }
#else
    uint8x16_t c[4];
    for (int k = 0; k < 4; ++k)
      c[k] = vld1q_u8(reinterpret_cast<const uint8_t *>(p + 16 * k));
    uint8x16_t eq[4];
    for (int k = 0; k < 4; ++k)
      eq[k] = vceqq_u8(c[k], vdupq_n_u8(static_cast<uint8_t>(q)));
    quote = to_mask(eq);
    for (int k = 0; k < 4; ++k)
      eq[k] = vceqq_u8(c[k], vdupq_n_u8(static_cast<uint8_t>(d)));
    delim = to_mask(eq);
    for (int k = 0; k < 4; ++k)
      eq[k] = vceqq_u8(c[k], vdupq_n_u8(static_cast<uint8_t>('\n')));
    lf = to_mask(eq);
  }

  // The spaces and tabs among the 64 bytes at `p`.
  static __CSV2_FORCE_INLINE__ unsigned long long blanks(const char *p) {
    uint8x16_t eq[4];
    for (int k = 0; k < 4; ++k) {
      const uint8x16_t c = vld1q_u8(reinterpret_cast<const uint8_t *>(p + 16 * k));
      eq[k] = vorrq_u8(vceqq_u8(c, vdupq_n_u8(static_cast<uint8_t>(' '))),
                       vceqq_u8(c, vdupq_n_u8(static_cast<uint8_t>('\t'))));
    }
    return to_mask(eq);
  }

  static __CSV2_FORCE_INLINE__ unsigned long long to_mask(const uint8x16_t (&eq)[4]) {
    static const uint8_t weights[16] = {1, 2, 4, 8, 16, 32, 64, 128,
                                        1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t w = vld1q_u8(weights);
    uint8x16_t sum = vpaddq_u8(vpaddq_u8(vandq_u8(eq[0], w), vandq_u8(eq[1], w)),
                               vpaddq_u8(vandq_u8(eq[2], w), vandq_u8(eq[3], w)));
    sum = vpaddq_u8(sum, sum);
    return vgetq_lane_u64(vreinterpretq_u64_u8(sum), 0);
  }
#endif

  // Bit k of the result is the XOR of bits 0..k of x: for a quote mask, set
  // where an odd number of quotes has been seen so far, this one included.
  static __CSV2_FORCE_INLINE__ unsigned long long prefix_xor(unsigned long long x) {
    x ^= x << 1;
    x ^= x << 2;
    x ^= x << 4;
    x ^= x << 8;
    x ^= x << 16;
    x ^= x << 32;
    return x;
  }
};
#endif

// Returns the index of the first '\n' in buffer[start, end) that is not
// inside a quoted field, or `end` if there is none. `start` must be the start
// of a row. A row must not be split in the middle of a quoted field that
// spans multiple physical lines, so RowIterator uses this instead of a plain
// memchr for '\n'.
//
// Fast path: find the next '\n', then check whether the line before it has
// any quote at all.
//
// A line with quotes is then read 64 bytes at a time. In well-formed CSV the
// quotes alternate between opening and closing a field (an escaped "" closes
// and reopens it), so the quoted parts of a block follow from the parity of
// the quotes before each byte. That holds as long as every quote that would
// open a field is at a field start, i.e. follows the start of the row or a
// delimiter (possibly with spaces or tabs in between), or the closing quote
// of an escaped pair. A block where one does not (a stray quote) is read one
// byte at a time with the rules above instead.
inline size_t find_unquoted_newline(const char *buffer, size_t start, size_t end, char quote,
                                    char delim) {
  const size_t newline = find_newline(buffer, start, end);
  size_t i = find_first_of_two(buffer, start, newline, quote, quote);
  if (i >= newline)
    return newline;

  // buffer[i] is the first quote of the row, outside any quoted field.
  bool quoted = false;
  // A quote at i would be at a field start (is_field_start).
  bool field_start = is_field_start(buffer, start, i, delim);
  // A quote at i could open a field: it is at a field start or buffer[i - 1]
  // is a quote that closed one.
  bool may_open = field_start;
  // buffer[i - 1] is a quote that closed a field.
  bool after_closing_quote = false;

  // Reads buffer[i, stop) one byte at a time; returns true if i is the
  // newline that ends the row. An escaped pair may move i to stop + 1.
  auto read_bytes = [&](size_t stop) -> bool {
    if (!quoted && after_closing_quote && i < end && buffer[i] == quote) {
      // second quote of an escaped pair that straddles the previous block
      quoted = true;
      ++i;
    }
    for (; i < stop; ++i) {
      const char c = buffer[i];
      if (c == '\n') {
        if (!quoted)
          return true;
      } else if (c == quote) {
        if (quoted) {
          if (i + 1 < end && buffer[i + 1] == quote)
            ++i; // escaped pair, the field stays open
          else
            quoted = false;
        } else if (is_field_start(buffer, start, i, delim)) {
          quoted = true;
        }
      }
    }
    // Escaped pairs are consumed whole above, so buffer[i - 1] is never a
    // closing quote with another quote at i.
    field_start = may_open = is_field_start(buffer, start, i, delim);
    after_closing_quote = false;
    return false;
  };

#if defined(__CSV2_HAS_BLOCK_MASKS__)
  while (i + 64 <= end) {
    const block_masks m(buffer + i, quote, delim);
    // Set inside quoted parts, and on the quotes that open them.
    const unsigned long long inside =
        block_masks::prefix_xor(m.quote) ^ (quoted ? ~0ull : 0ull);
    const unsigned long long opens = m.quote & inside;
    unsigned long long before_field = m.delim;
    unsigned long long bad = opens & ~(((before_field | m.quote) << 1) | (may_open ? 1ull : 0ull));
    if (bad) {
      // Spaces and tabs may separate a field start from its opening quote:
      // the carry of the addition runs through each run of blanks that
      // begins at a field start.
      const unsigned long long blank = block_masks::blanks(buffer + i) & ~m.delim;
      const unsigned long long starts = (m.delim << 1) | (field_start ? 1ull : 0ull);
      before_field |= blank & ~(blank + (starts & blank));
      bad &= ~(before_field << 1);
    }
    const unsigned long long row_end = m.lf & ~inside;
    if (!bad) {
      if (row_end)
        return i + static_cast<size_t>(count_trailing_zeros(row_end));
      quoted = inside >> 63;
      // If the blanks were not needed, a run of them that ends the block is
      // not marked as following a field start. A quote after it in the next
      // block then takes the byte path, which is slower but still correct.
      field_start = before_field >> 63;
      may_open = (before_field | m.quote) >> 63;
      after_closing_quote = !quoted && (m.quote >> 63);
      i += 64;
      continue;
    }
    // The bytes before the first bad quote are read correctly.
    if (row_end & ((bad & (~bad + 1)) - 1))
      return i + static_cast<size_t>(count_trailing_zeros(row_end));
    if (read_bytes(i + 64))
      return i;
  }
#endif
  if (read_bytes(end))
    return i;
  return end;
}

// If the byte immediately before `end` is a '\r', returns end - 1 so that a
// CRLF line ending (the terminator RFC4180 actually specifies) doesn't leave
// a stray carriage return attached to the row's last cell. `start` bounds
// the check so an empty row isn't underflowed.
inline size_t trim_trailing_cr(const char *buffer, size_t start, size_t end) {
  if (end > start && buffer[end - 1] == '\r')
    return end - 1;
  return end;
}

} // namespace detail
} // namespace csv2

namespace csv2 {

template <class delimiter = delimiter<','>, class quote_character = quote_character<'"'>,
          class first_row_is_header = first_row_is_header<true>,
          class trim_policy = trim_policy::trim_whitespace>
class Reader {
  #if __CSV2_HAS_MMAN_H__
  mio::mmap_source mmap_;          // mmap source
  #endif
  const char *buffer_{nullptr};    // pointer to memory-mapped data
  size_t buffer_size_{0};          // mapped length of buffer
  size_t header_start_{0};         // start index of header (cache)
  size_t header_end_{0};           // end index of header (cache)

public:
  #if __CSV2_HAS_MMAN_H__
  // Use this if you'd like to mmap the CSV file
  template <typename StringType> bool mmap(StringType &&filename) {
    // Use the non-throwing overload: the constructor-based API requires
    // exceptions, which may be disabled (e.g. built with -fno-exceptions).
    std::error_code error;
    mmap_.map(filename, error);
    if (error || !mmap_.is_open() || !mmap_.is_mapped())
      return false;
    buffer_ = mmap_.data();
    buffer_size_ = mmap_.mapped_length();
    return true;
  }
  #endif

  // Use this if you have the CSV contents
  // in an std::string already
  template <typename StringType> bool parse(StringType &&contents) {
    buffer_ = std::forward<StringType>(contents).c_str();
    buffer_size_ = contents.size();
    return buffer_size_ > 0;
  }


  // Use this if you already have the CSV contents
  // in a std::string_view 
#if ((defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || __cplusplus >= 201703L)
  bool parse_view(std::string_view sv) {
    buffer_ = sv.data();
    buffer_size_ = sv.size();
    return buffer_size_ > 0;
  }
#endif


  class RowIterator;
  class Row;
  class CellIterator;

  class Cell {
    const char *buffer_{nullptr}; // Pointer to memory-mapped buffer
    size_t start_{0};             // Start index of cell content
    size_t end_{0};               // End index of cell content
    bool escaped_{false};         // Does the cell have escaped content?
    friend class Row;
    friend class CellIterator;

  public:
  
	// returns a view on the cell's contents if C++17 available
	#if ((defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || __cplusplus >= 201703L)
      std::string_view read_view() const {
      const auto new_start_end = trim_policy::trim(buffer_, start_, end_);
      return std::string_view(buffer_ + new_start_end.first, new_start_end.second- new_start_end.first);
      }
	#endif
    // Returns the raw_value of the cell without handling escaped
    // content, e.g., cell containing """foo""" will be returned
    // as is
    template <typename Container> void read_raw_value(Container &result) const {
      if (start_ >= end_)
        return;
      result.insert(result.end(), buffer_ + start_, buffer_ + end_);
    }

    // If cell is escaped, convert and return correct cell contents,
    // e.g., """foo""" => ""foo""
    template <typename Container> void read_value(Container &result) const {
      if (start_ >= end_)
        return;
      const auto new_start_end = trim_policy::trim(buffer_, start_, end_);
      result.insert(result.end(), buffer_ + new_start_end.first, buffer_ + new_start_end.second);
      // An empty quoted field ("") has no content to escape and must resolve
      // to an empty value rather than a single leftover quote character.
      if (result.size() == 2 && result[0] == quote_character::value &&
          result[1] == quote_character::value) {
        result.clear();
        return;
      }
      for (size_t i = 1; i < result.size(); ++i) {
        if (result[i] == quote_character::value && result[i - 1] == quote_character::value) {
          result.erase(i - 1, 1);
        }
      }
    }
  };

  class Row {
    const char *buffer_{nullptr}; // Pointer to memory-mapped buffer
    size_t start_{0};             // Start index of row content
    size_t end_{0};               // End index of row content
    friend class RowIterator;
    friend class Reader;

  public:
    // address of row
    const char *address() const { return buffer_; }
	// returns the char length of the row
	size_t length() const { return end_ - start_; }

    // Returns the raw_value of the row
    template <typename Container> void read_raw_value(Container &result) const {
      if (start_ >= end_)
        return;
      result.insert(result.end(), buffer_ + start_, buffer_ + end_);
    }

    class CellIterator {
      friend class Row;
      const char *buffer_;
      size_t buffer_size_;
      size_t start_;
      size_t current_;
      size_t end_;
      size_t next_; // start of the next cell, or end_ + 1 once iteration is complete

    public:
      CellIterator(const char *buffer, size_t buffer_size, size_t start, size_t end)
          : buffer_(buffer), buffer_size_(buffer_size), start_(start), current_(start),
            end_(end), next_(start) {
        // An iterator with no content ahead of it (e.g. a blank row) has no cells.
        if (start_ >= end_)
          current_ = end_ + 1;
      }

      CellIterator &operator++() {
        current_ = next_;
        return *this;
      }

      CellIterator operator++(int) {
        CellIterator current = *this;
        ++(*this);
        return current;
      }

      Cell operator*() {
        bool escaped{false};
        class Cell cell;
        cell.buffer_ = buffer_;
        cell.start_ = current_;
        cell.end_ = end_;

        // See the quote rules above find_unquoted_newline: only a quote at the
        // start of the field, after optional spaces or tabs, opens a quoted
        // field.
        size_t i = current_;
        while (i < end_ && (buffer_[i] == ' ' || buffer_[i] == '\t') &&
               buffer_[i] != delimiter::value)
          ++i;
        if (i < end_ && buffer_[i] == quote_character::value) {
          // Quoted fields are typically short, so a plain scalar scan (no
          // function-call/vector-setup overhead) is used here instead of a
          // vectorized search.
          ++i;
          for (; i < end_; i++) {
            if (buffer_[i] != quote_character::value)
              continue;
            if (i + 1 < end_ && buffer_[i + 1] == quote_character::value) {
              // escaped quote ("") within the quoted field: skip the pair,
              // the field remains open
              escaped = true;
              i++;
            } else {
              // genuine closing quote
              ++i;
              break;
            }
          }
        } else {
          i = current_;
        }

        // Unquoted content, or what follows a closing quote: quotes are
        // ordinary characters here, so jump ahead in bulk (vectorized where
        // available) to the next delimiter. A closing quote is normally
        // followed by the delimiter itself: no need to set up a search.
        if (i < end_ && buffer_[i] != delimiter::value)
          i = detail::find_first_of_two(buffer_, i + 1, end_, delimiter::value,
                                         delimiter::value);
        if (i < end_) {
          cell.end_ = i;
          cell.escaped_ = escaped;
          next_ = i + 1;
          return cell;
        }
        // Reached the end of the row's content with no trailing delimiter found:
        // this is the last cell and no further (empty) cell follows.
        cell.end_ = i;
        cell.escaped_ = escaped;
        next_ = end_ + 1;
        return cell;
      }

      bool operator!=(const CellIterator &rhs) { return current_ != rhs.current_; }

      // Proxy returned by operator-> so that icell->read_value(...) works.
      class CellProxy {
        Cell cell_;

      public:
        explicit CellProxy(Cell cell) : cell_(cell) {}
        Cell *operator->() { return &cell_; }
        const Cell *operator->() const { return &cell_; }
      };

      CellProxy operator->() { return CellProxy(**this); }
    };

    CellIterator begin() const { return CellIterator(buffer_, end_ - start_, start_, end_); }
    CellIterator end() const { return CellIterator(buffer_, end_ - start_, end_, end_); }
  };

  class RowIterator {
    friend class Reader;
    const char *buffer_;
    size_t buffer_size_;
    size_t start_;
    size_t end_;
    size_t next_; // start of the next row; tracked separately from end_
                  // since end_ may be trimmed of a trailing CRLF '\r'

  public:
    RowIterator(const char *buffer, size_t buffer_size, size_t start)
        : buffer_(buffer), buffer_size_(buffer_size), start_(start), end_(start_), next_(start_) {}

    RowIterator &operator++() {
      start_ = next_;
      end_ = start_;
      return *this;
    }

    Row operator*() {
      Row result;
      result.buffer_ = buffer_;
      result.start_ = start_;
      result.end_ = end_;

      const size_t newline_pos =
          detail::find_unquoted_newline(buffer_, start_, buffer_size_, quote_character::value,
                                        delimiter::value);
      if (newline_pos < buffer_size_) {
        end_ = detail::trim_trailing_cr(buffer_, start_, newline_pos);
        result.end_ = end_;
        next_ = newline_pos + 1;
      } else {
        // last row
        end_ = detail::trim_trailing_cr(buffer_, start_, buffer_size_);
        result.end_ = end_;
        next_ = buffer_size_ + 1;
      }
      return result;
    }

    bool operator==(const RowIterator &rhs) const {
      // Advancing past a final newline reaches buffer_size_, while end()
      // and a final row without a newline use buffer_size_ + 1. Both are EOF.
      const size_t position = start_ < buffer_size_ ? start_ : buffer_size_;
      const size_t rhs_position =
          rhs.start_ < rhs.buffer_size_ ? rhs.start_ : rhs.buffer_size_;
      return buffer_ == rhs.buffer_ && buffer_size_ == rhs.buffer_size_ &&
             position == rhs_position;
    }

    bool operator!=(const RowIterator &rhs) const { return !(*this == rhs); }
  };

  RowIterator begin() const {
    if (buffer_size_ == 0)
      return end();
    if (first_row_is_header::value) {
      const auto header_indices = header_indices_();
      return RowIterator(buffer_, buffer_size_, header_indices.second  > 0 ? header_indices.second + 1 : 0);
    } else {
      return RowIterator(buffer_, buffer_size_, 0);
    }
  }

  RowIterator end() const { return RowIterator(buffer_, buffer_size_, buffer_size_ + 1); }

private:
  // Returns {0, position of the header's unquoted terminating newline} (or
  // {0, 0} if there is none). The second value is the raw newline position,
  // not CRLF-trimmed, since begin() uses it as-is to find where data rows
  // start; header()'s own Row span is trimmed independently.
  std::pair<size_t, size_t> header_indices_() const {
    size_t start = 0, end = 0;

    const size_t newline_pos = detail::find_unquoted_newline(buffer_, start, buffer_size_,
                                                             quote_character::value, delimiter::value);
    if (newline_pos < buffer_size_)
      end = newline_pos;
    return {start, end};
  }

public:

  Row header() const {
    size_t start = 0, end = 0;
    Row result;
    result.buffer_ = buffer_;
    result.start_ = start;
    result.end_ = end;

    const size_t newline_pos = detail::find_unquoted_newline(buffer_, start, buffer_size_,
                                                             quote_character::value, delimiter::value);
    if (newline_pos < buffer_size_) {
      end = detail::trim_trailing_cr(buffer_, start, newline_pos);
      result.end_ = end;
    }
    return result;
  }

  /**
   * @returns The number of rows (excluding the header)
  */
  size_t rows(bool ignore_empty_lines = false) const {
    size_t result{0};
    if (!buffer_ || buffer_size_ == 0)
      return result;
    
    // Count the first row if not header
    if (not first_row_is_header::value
        and (not ignore_empty_lines
        or *(static_cast<const char*>(buffer_)) != '\r'))
      ++result;

    for (size_t pos = 0; pos < buffer_size_;) {
      const size_t newline_pos = detail::find_unquoted_newline(buffer_, pos, buffer_size_,
                                                               quote_character::value, delimiter::value);
      if (newline_pos >= buffer_size_)
        break;
      if (not (ignore_empty_lines
          and (newline_pos >= buffer_size_ - 1
          or buffer_[newline_pos + 1] == '\r')))
        ++result;
      pos = newline_pos + 1;
    }
    return result;
  }

  size_t cols() const {
    size_t result{0};
    for (const auto cell : header())
      result += 1;
    return result;
  }
};
} // namespace csv2
