// Any bytes may arrive as an HTTP request. Follows ObsServer::handle_client().
//
// Pages on any loopback origin and port are let in on purpose, so nothing here expects them to be refused.
#include "require.hpp"
#include "server/http_protocol.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>

using namespace ofe;

namespace {

bool lies_inside(std::string_view part, std::string_view whole) {
    const std::less_equal<const char*> le;
    return part.empty() || (le(whole.data(), part.data()) && le(part.data() + part.size(), whole.data() + whole.size()));
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
    const std::string_view raw(reinterpret_cast<const char*>(data), size);
    const size_t hdr_end = raw.find("\r\n\r\n");
    if (hdr_end == std::string_view::npos) return 0;
    const std::string_view header_block = raw.substr(0, hdr_end + 2);

    HttpRequestLine line;
    if (!parse_http_request_line(header_block, line) || !validate_http_header_block(header_block)) return 0;
    for (const std::string_view part : {line.method, line.target, line.query, line.version}) {
        REQUIRE(lies_inside(part, header_block));
    }
    for (const std::string_view key : {"name", "mirror", ""}) {
        if (const auto value = find_query_param(line.query, key)) REQUIRE(lies_inside(*value, line.query));
    }

    const HostHeader host = extract_host_header(header_block);
    const OriginHeader origin = extract_origin_header(header_block);
    const std::string_view sec_fetch_site = extract_sec_fetch_site(header_block);
    REQUIRE(lies_inside(host.value, header_block) && lies_inside(origin.value, header_block));
    // "cross-site" also stands for a header that is empty or contradicts itself.
    REQUIRE(sec_fetch_site == "cross-site" || lies_inside(sec_fetch_site, header_block));

    for (const std::string_view bind_host : {"127.0.0.1", "0.0.0.0", "::1"}) {
        if (host.present) is_allowed_host(host.value, bind_host, 8787);
        is_allowed_origin_for_request(origin, sec_fetch_site, host.value, bind_host, 8787);
    }

    // The origin is sent back to the browser, so it must not be able to add a header of its own.
    std::string cors;
    append_loopback_cors_header(cors, origin.value);
    REQUIRE(cors.empty() || (cors.ends_with("\r\n") && cors.find(origin.value) != std::string::npos));
    REQUIRE(origin.value.find_first_of("\r\n") == std::string_view::npos);
    return 0;
}
