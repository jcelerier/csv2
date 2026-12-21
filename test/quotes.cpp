#include "doctest.hpp"
#ifdef CSV2_SINGLE_HEADER
#include <csv2/csv2.hpp>
#else
#include <csv2/reader.hpp>
#endif
#include <cstdint>
#include <string>
#include <vector>
using doctest::test_suite;

// Quote handling: a quote opens a quoted field only at the start of a field
// (RFC 4180). A stray quote inside an unquoted field is an ordinary character.

namespace {
using Rows = std::vector<std::vector<std::string>>;

template <char Delim = ','> Rows parse_rows(const std::string &input) {
  csv2::Reader<csv2::delimiter<Delim>, csv2::quote_character<'"'>,
               csv2::first_row_is_header<false>, csv2::trim_policy::no_trimming>
      csv;
  // An exact-size copy, so that a read past the end shows under ASAN.
  const std::vector<char> buffer(input.begin(), input.end());
#if ((defined(_MSVC_LANG) && _MSVC_LANG >= 201703L) || __cplusplus >= 201703L)
  csv.parse_view(std::string_view(buffer.data(), buffer.size()));
#else
  csv.parse(input);
#endif
  Rows rows;
  for (const auto row : csv) {
    std::vector<std::string> cells;
    for (const auto cell : row) {
      std::string value;
      cell.read_raw_value(value);
      cells.push_back(value);
    }
    rows.push_back(cells);
  }
  return rows;
}

// Character-by-character model of the quote rules, independent of the
// reader's SIMD scanning. Cells are raw (quotes kept), rows lose a trailing
// '\r', an empty row has no cells.
Rows reference_rows(const std::string &input, char delim) {
  enum { field_start, unquoted, quoted } state = field_start;
  Rows rows;
  std::vector<std::string> cells;
  std::string row_text; // raw text of the current row, for the '\r' rule
  std::vector<size_t> cell_starts{0};

  auto finish_row = [&] {
    size_t end = row_text.size();
    if (end > 0 && row_text[end - 1] == '\r')
      --end;
    std::vector<std::string> out;
    if (end > 0) {
      for (size_t c = 0; c < cell_starts.size(); ++c) {
        const size_t s = cell_starts[c];
        const size_t e = c + 1 < cell_starts.size() ? cell_starts[c + 1] - 1 : end;
        out.push_back(s < e ? row_text.substr(s, e - s) : std::string{});
      }
    }
    rows.push_back(out);
    row_text.clear();
    cell_starts.assign(1, 0);
    state = field_start;
  };

  for (size_t i = 0; i < input.size(); ++i) {
    const char c = input[i];
    switch (state) {
    case field_start:
      if (c == delim) {
        row_text += c;
        cell_starts.push_back(row_text.size());
        continue;
      }
      if (c == '\n') {
        finish_row();
        continue;
      }
      row_text += c;
      if (c == '"')
        state = quoted;
      else if (c != ' ' && c != '\t')
        state = unquoted;
      break;
    case unquoted:
      if (c == delim) {
        row_text += c;
        cell_starts.push_back(row_text.size());
        state = field_start;
      } else if (c == '\n') {
        finish_row();
      } else {
        row_text += c;
      }
      break;
    case quoted:
      row_text += c;
      if (c == '"') {
        if (i + 1 < input.size() && input[i + 1] == '"') {
          row_text += '"';
          ++i;
        } else {
          state = unquoted; // what follows a closing quote is ordinary content
        }
      }
      break;
    }
  }
  if (!row_text.empty() || cell_starts.size() > 1)
    finish_row();
  return rows;
}
} // namespace

TEST_CASE("A stray quote in an unquoted field is an ordinary character" *
          test_suite("Quotes")) {
  const auto rows = parse_rows("x\"y,2\n3,4\n5,6\n");
  REQUIRE(rows == Rows{{"x\"y", "2"}, {"3", "4"}, {"5", "6"}});
}

TEST_CASE("A stray quote at the end of the last field does not swallow later rows" *
          test_suite("Quotes")) {
  REQUIRE(parse_rows("1,2,x\"y\n3,4,z\n5,6,w\n") ==
          Rows{{"1", "2", "x\"y"}, {"3", "4", "z"}, {"5", "6", "w"}});
  REQUIRE(parse_rows("1,x\"y,a\n3,4,z\n") == Rows{{"1", "x\"y", "a"}, {"3", "4", "z"}});
  REQUIRE(parse_rows("1,ab\"\n2,3\n") == Rows{{"1", "ab\""}, {"2", "3"}});
}

TEST_CASE("A stray quote does not change the row count" * test_suite("Quotes")) {
  using Reader = csv2::Reader<csv2::delimiter<','>, csv2::quote_character<'"'>,
                              csv2::first_row_is_header<true>>;
  const std::string with_quote = "a,b\nx\"y,2\n3,4\n5,6\n";
  const std::string without_quote = "a,b\nxqy,2\n3,4\n5,6\n";
  Reader csv, reference;
  csv.parse(with_quote);
  reference.parse(without_quote);
  REQUIRE(csv.rows() == reference.rows());
  REQUIRE(csv.cols() == 2);
  size_t rows{0};
  for (const auto row : csv) {
    (void)row;
    ++rows;
  }
  REQUIRE(rows == 3);
}

TEST_CASE("A quoted field may span several lines" * test_suite("Quotes")) {
  REQUIRE(parse_rows("a,\"line1\nline2\nline3\",b\nc,d\n") ==
          Rows{{"a", "\"line1\nline2\nline3\"", "b"}, {"c", "d"}});
  REQUIRE(parse_rows("\"x\ny\"\n1\n") == Rows{{"\"x\ny\""}, {"1"}});
}

TEST_CASE("A quoted field opened after a stray quote spans several lines" *
          test_suite("Quotes")) {
  // Quote parity over the line is even here, but the second quote opens a field.
  REQUIRE(parse_rows("x\"y,\"a\nb\"\n1,2\n") == Rows{{"x\"y", "\"a\nb\""}, {"1", "2"}});
}

TEST_CASE("\"\" is an escaped quote inside a quoted field" * test_suite("Quotes")) {
  REQUIRE(parse_rows("\"a\"\"b\",c\n\"\"\"\",d\n\"\",e\n") ==
          Rows{{"\"a\"\"b\"", "c"}, {"\"\"\"\"", "d"}, {"\"\"", "e"}});
  // An escaped quote followed by a line break and a delimiter keeps the field open.
  REQUIRE(parse_rows("\"a\"\"\n,b\",c\n1\n") == Rows{{"\"a\"\"\n,b\"", "c"}, {"1"}});

  csv2::Reader<csv2::delimiter<','>, csv2::quote_character<'"'>,
               csv2::first_row_is_header<false>>
      csv;
  const std::string input = "\"a\"\"b\",c\n";
  csv.parse(input);
  std::string value;
  (*(*csv.begin()).begin()).read_value(value);
  REQUIRE(value == "\"a\"b\"");
}

TEST_CASE("A quote right after a delimiter opens a quoted field" * test_suite("Quotes")) {
  REQUIRE(parse_rows("1,\"a,b\",2\n") == Rows{{"1", "\"a,b\"", "2"}});
  REQUIRE(parse_rows("1,\"a,b\"\n") == Rows{{"1", "\"a,b\""}});
  REQUIRE(parse_rows(",\"\n\"\n") == Rows{{"", "\"\n\""}});
}

TEST_CASE("Spaces before an opening quote are allowed" * test_suite("Quotes")) {
  REQUIRE(parse_rows("1, \"a,b\",2\n3\n") == Rows{{"1", " \"a,b\"", "2"}, {"3"}});
  REQUIRE(parse_rows("1,\t \"a\nb\"\n3\n") == Rows{{"1", "\t \"a\nb\""}, {"3"}});
  // ... but not other characters
  REQUIRE(parse_rows("1, x\"a,b\"\n3\n") == Rows{{"1", " x\"a", "b\""}, {"3"}});
}

TEST_CASE("A tab delimiter is not skipped as leading whitespace" * test_suite("Quotes")) {
  REQUIRE(parse_rows<'\t'>("a\t\t\"x\ty\"\n1\n") == Rows{{"a", "", "\"x\ty\""}, {"1"}});
  REQUIRE(parse_rows<'\t'>("a\tx\"y\tz\n1\n") == Rows{{"a", "x\"y", "z"}, {"1"}});
}

TEST_CASE("Text after a closing quote stays in the cell; its quotes are ordinary" *
          test_suite("Quotes")) {
  REQUIRE(parse_rows("\"a\"b,c\n1\n") == Rows{{"\"a\"b", "c"}, {"1"}});
  REQUIRE(parse_rows("\"a\"b\"c,d\n1\n") == Rows{{"\"a\"b\"c", "d"}, {"1"}});
  REQUIRE(parse_rows("\"a\" \"b\nc\n") == Rows{{"\"a\" \"b"}, {"c"}});
}

TEST_CASE("Quoted fields with CRLF line endings" * test_suite("Quotes")) {
  REQUIRE(parse_rows("a,\"b\r\nc\"\r\nx\"y,2\r\n3,4\r\n") ==
          Rows{{"a", "\"b\r\nc\""}, {"x\"y", "2"}, {"3", "4"}});
}

TEST_CASE("The last field is quoted and the buffer has no final newline" *
          test_suite("Quotes")) {
  REQUIRE(parse_rows("1,2\n3,\"4\"") == Rows{{"1", "2"}, {"3", "\"4\""}});
  REQUIRE(parse_rows("1,2\n3,\"a\nb\"") == Rows{{"1", "2"}, {"3", "\"a\nb\""}});
  REQUIRE(parse_rows("1,2\r\n3,\"4\"\r") == Rows{{"1", "2"}, {"3", "\"4\""}});
}

TEST_CASE("An unterminated quoted field runs to the end of the buffer" *
          test_suite("Quotes")) {
  REQUIRE(parse_rows("1,\"a\n2,3\n") == Rows{{"1", "\"a\n2,3\n"}});
}

TEST_CASE("Quotes around the 16- and 64-byte SIMD block boundaries" * test_suite("Quotes")) {
  for (size_t length : {14u, 15u, 16u, 17u, 18u, 30u, 31u, 32u, 33u, 34u, 47u, 48u, 49u, 62u,
                        63u, 64u, 65u, 66u, 127u, 128u, 129u}) {
    CAPTURE(length);
    const std::string pad(length, 'p');
    // stray quote at byte `length` of the buffer, of the row and of the cell
    REQUIRE(parse_rows(pad + "\"y,2\n3,4\n") == Rows{{pad + "\"y", "2"}, {"3", "4"}});
    // stray quote as the last byte before the newline
    REQUIRE(parse_rows(pad + "\"\n3,4\n") == Rows{{pad + "\""}, {"3", "4"}});
    // stray quote in the second row
    REQUIRE(parse_rows("a\n" + pad + "\"\n3\n") == Rows{{"a"}, {pad + "\""}, {"3"}});
    // a quoted multi-line field whose opening quote is at byte `length`
    const std::string head = std::string(length - 1, 'p') + ",";
    REQUIRE(parse_rows(head + "\"a\nb\",c\n3\n") ==
            Rows{{std::string(length - 1, 'p'), "\"a\nb\"", "c"}, {"3"}});
    // a quoted field whose closing quote is at byte `length`
    const std::string body(length - 1, 'q');
    REQUIRE(parse_rows("\"" + body + "\n\",2\n3\n") ==
            Rows{{"\"" + body + "\n\"", "2"}, {"3"}});
    // a quoted field ending the buffer, closing quote as the last byte
    REQUIRE(parse_rows("1\n\"" + body + "\"") == Rows{{"1"}, {"\"" + body + "\""}});
    // escaped quote pair straddling byte `length`
    const std::string esc = "\"" + std::string(length - 1, 'e') + "\"\"\n,\"";
    REQUIRE(parse_rows(esc + ",z\n4\n") == Rows{{esc, "z"}, {"4"}});
  }
}

TEST_CASE("Blanks across a 64-byte block boundary before a quote" * test_suite("Quotes")) {
  // The block scanner starts at the row's first quote. Text, then blanks
  // that start the next block, then a quote: the quote is ordinary. After a
  // delimiter instead of text, it opens a field.
  for (size_t length = 54; length < 70; ++length) {
    for (const char *blanks : {" ", "  ", "\t \t"}) {
      CAPTURE(length);
      const std::string text(length, 'b');
      // a long last row, so that the second block is read as a block too
      const std::string last(80, 'p');
      const std::string stray = "\"a\"," + text + blanks + "\"z\n1,2\n" + last;
      REQUIRE(parse_rows(stray) ==
              Rows{{"\"a\"", text + blanks + "\"z"}, {"1", "2"}, {last}});
      const std::string opening = "\"a\"," + text + "," + blanks + "\"z\n\",2\n" + last;
      REQUIRE(parse_rows(opening) ==
              Rows{{"\"a\"", text, blanks + std::string("\"z\n\""), "2"}, {last}});
    }
  }
}

namespace {
struct xorshift {
  std::uint64_t state = 0x9E3779B97F4A7C15ull;
  std::uint64_t operator()() {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
  }
};
} // namespace

TEST_CASE("Rows and cells of random bytes agree with a character-by-character model" *
          test_suite("Quotes")) {
  xorshift next;
  const char alphabet[] = {'a', 'b', ',', '"', '"', '\n', '\r', ' ', '\t'};
  for (int iteration = 0; iteration < 200000; ++iteration) {
    std::string input(next() % (iteration % 4 == 0 ? 300 : 70), ' ');
    for (auto &c : input)
      c = alphabet[next() % sizeof(alphabet)];
    CAPTURE(input);
    REQUIRE(parse_rows<','>(input) == reference_rows(input, ','));
    REQUIRE(parse_rows<'\t'>(input) == reference_rows(input, '\t'));
  }
}

TEST_CASE("Rows and cells of mostly well-formed CSV agree with a character-by-character model" *
          test_suite("Quotes")) {
  // Long rows of valid fields take the block scanner; the occasional stray
  // quote or space before an opening quote makes it fall back to bytes.
  xorshift next;
  for (int iteration = 0; iteration < 20000; ++iteration) {
    std::string input;
    const int rows = 1 + static_cast<int>(next() % 6);
    for (int r = 0; r < rows; ++r) {
      const int fields = 1 + static_cast<int>(next() % 12);
      for (int f = 0; f < fields; ++f) {
        if (f > 0)
          input += ',';
        const std::string word(next() % 20, static_cast<char>('a' + next() % 26));
        switch (next() % 16) {
        case 0: // stray quote
          input += word + "\"" + word;
          break;
        case 1: // spaces or tabs before an opening quote
          input += std::string(next() % 70, (next() % 2) ? ' ' : '\t') + "\"" + word + "\"";
          break;
        case 2: // escaped quotes, delimiters and line breaks inside quotes
          input += "\"" + word + "\"\"," + word + "\n\"\"\"";
          break;
        case 3:
          input += "\"\"";
          break;
        case 4: // text after a closing quote
          input += "\"" + word + "\"x\"" + word;
          break;
        default:
          input += (next() % 2) ? word : "\"" + word + "\"";
          break;
        }
      }
      input += (next() % 3 == 0) ? "\r\n" : "\n";
    }
    if (next() % 4 == 0)
      input.pop_back();
    CAPTURE(input);
    REQUIRE(parse_rows<','>(input) == reference_rows(input, ','));
  }
}
