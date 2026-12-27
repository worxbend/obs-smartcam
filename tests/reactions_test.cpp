#include "features/gesture_reactions.hpp"
#include "server/obs_server.hpp"
#include "test_hands.hpp"
#include "test_http_helpers.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ofe;

void extend_finger(HandLandmarks& h, int mcp, float tip_dx, float len = 95.0f) {
    const float mx = h.points[mcp].x;
    const float my = h.points[mcp].y;
    h.points[mcp + 1] = {mx + tip_dx * 0.35f, my - len * 0.38f, 0.0f};
    h.points[mcp + 2] = {mx + tip_dx * 0.70f, my - len * 0.72f, 0.0f};
    h.points[mcp + 3] = {mx + tip_dx, my - len, 0.0f};
}

HandLandmarks make_thumbs_down(float cx, float cy) {
    HandLandmarks h = make_base_hand(cx, cy);
    // Invert palm horizontally so knuckles are above thumb pointing DOWN
    h.points[0] = {cx, cy - 50.0f, 0.0f};
    h.points[5] = {cx - 28.0f, cy + 10.0f, 0.0f};
    h.points[9] = {cx - 6.0f, cy + 12.0f, 0.0f};
    h.points[13] = {cx + 16.0f, cy + 10.0f, 0.0f};
    h.points[17] = {cx + 36.0f, cy + 6.0f, 0.0f};
    for (int f = 0; f < 4; ++f) {
        const int mcp = 5 + f * 4;
        const float mx = h.points[mcp].x;
        const float my = h.points[mcp].y;
        h.points[mcp + 1] = {mx, my + 10.0f, 0.0f};
        h.points[mcp + 2] = {mx, my - 4.0f, 0.0f};
        h.points[mcp + 3] = {mx, my - 12.0f, 0.0f};
    }
    h.points[1] = {cx - 18.0f, cy - 10.0f, 0.0f};
    h.points[2] = {cx - 22.0f, cy + 18.0f, 0.0f};
    h.points[3] = {cx - 24.0f, cy + 56.0f, 0.0f};
    h.points[4] = {cx - 24.0f, cy + 98.0f, 0.0f};
    return h;
}

HandLandmarks make_peace(float cx, float cy) {
    HandLandmarks h = make_base_hand(cx, cy);
    extend_finger(h, 5, -24.0f, 98.0f); // index angled left
    extend_finger(h, 9, +24.0f, 102.0f); // middle angled right
    return h;
}

HandLandmarks make_rock_on(float cx, float cy) {
    HandLandmarks h = make_base_hand(cx, cy);
    extend_finger(h, 5, -10.0f, 96.0f); // index up
    extend_finger(h, 17, +14.0f, 84.0f); // pinky up
    return h;
}

HandLandmarks make_open_palm(float cx, float cy) {
    HandLandmarks h = make_base_hand(cx, cy);
    extend_finger(h, 5, -18.0f, 95.0f);
    extend_finger(h, 9, -4.0f, 102.0f);
    extend_finger(h, 13, +10.0f, 96.0f);
    extend_finger(h, 17, +24.0f, 84.0f);
    return h;
}

HandLandmarks make_fist(float cx, float cy) {
    // Base hand already has all 4 fingers curled and neutral tucked thumb.
    return make_base_hand(cx, cy);
}

HandLandmarks make_unknown_pose(float cx, float cy) {
    // Only index finger extended (pointing) -> neither Peace, RockOn, OpenPalm, nor Fist.
    HandLandmarks h = make_base_hand(cx, cy);
    extend_finger(h, 5, -6.0f, 96.0f);
    return h;
}

std::pair<HandLandmarks, HandLandmarks> make_two_hand_heart(float cx, float cy) {
    HandLandmarks left = make_base_hand(cx - 85.0f, cy + 10.0f);
    HandLandmarks right = make_base_hand(cx + 85.0f, cy + 10.0f);
    // Curved index arches meeting at top center (cx, cy - 50)
    left.points[6] = {cx - 42.0f, cy - 68.0f, 0.0f};
    left.points[8] = {cx - 6.0f, cy - 48.0f, 0.0f};
    right.points[6] = {cx + 42.0f, cy - 68.0f, 0.0f};
    right.points[8] = {cx + 6.0f, cy - 48.0f, 0.0f};
    // Thumbs meeting at bottom point (cx, cy + 28)
    left.points[4] = {cx - 5.0f, cy + 28.0f, 0.0f};
    right.points[4] = {cx + 5.0f, cy + 28.0f, 0.0f};
    return {left, right};
}

void make_overlap_finger(HandLandmarks& h, int mcp) {
    const float wx = h.points[0].x;
    const float mx = h.points[mcp].x;
    const float my = h.points[mcp].y;
    const float px = mx;
    const float py = my - 45.0f;
    h.points[mcp + 1] = {px, py, 0.0f};
    h.points[mcp + 2] = {px + 20.0f, py - 8.0f, 0.0f};
    const float dir = (mx >= wx) ? 1.0f : -1.0f;
    h.points[mcp + 3] = {px + dir * 47.7f, py - 15.0f, 0.0f};
}

void test_single_hand_poses_and_all_reaction_candidates() {
    // 1. Single-hand pose classification
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto td1 = make_thumbs_down(350.0f, 360.0f);
    const auto td2 = make_thumbs_down(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);
    const auto rk1 = make_rock_on(350.0f, 360.0f);
    const auto rk2 = make_rock_on(850.0f, 360.0f);
    const auto [hl, hr] = make_two_hand_heart(640.0f, 360.0f);

    CHECK(classify_hand_pose(tu1) == HandPose::ThumbsUp);
    CHECK(classify_hand_pose(td1) == HandPose::ThumbsDown);
    CHECK(classify_hand_pose(pc1) == HandPose::Peace);
    CHECK(classify_hand_pose(rk1) == HandPose::RockOn);
    CHECK(is_two_hand_heart(hl, hr));

    // 2. All 8 Apple Reaction candidates
    CHECK(detect_reaction_candidate({tu1}) == ReactionKind::ThumbsUp);
    CHECK(detect_reaction_candidate({td1}) == ReactionKind::ThumbsDown);
    CHECK(detect_reaction_candidate({tu1, tu2}) == ReactionKind::Fireworks);
    CHECK(detect_reaction_candidate({td1, td2}) == ReactionKind::Rain);
    CHECK(detect_reaction_candidate({pc1}) == ReactionKind::Balloons);
    CHECK(detect_reaction_candidate({pc1, pc2}) == ReactionKind::Confetti);
    CHECK(detect_reaction_candidate({hl, hr}) == ReactionKind::Hearts);
    CHECK(detect_reaction_candidate({rk1, rk2}) == ReactionKind::Lasers);
}

void test_hold_debounce_and_two_hand_promotion() {
    // 3. Hold-to-trigger debounce + seamless 1-hand -> 2-hand promotion
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);

    ReactionConfig rcfg;
    rcfg.hold_ms = 600;
    rcfg.cooldown_ms = 2000;
    rcfg.duration_ms = 3000;
    ReactionTrigger trig(rcfg);

    auto s1 = trig.update({tu1}, 1280, 720, 1000);
    CHECK(!s1.active && s1.candidate_id == "thumbs_up");

    auto s2 = trig.update({tu1, tu2}, 1280, 720, 1200);
    CHECK(!s2.active && s2.candidate_id == "fireworks" && s2.hold_progress > 0.25f);

    auto s2b = trig.update({tu1}, 1280, 720, 1350);
    CHECK(!s2b.active && s2b.candidate_id == "fireworks");

    auto s3 = trig.update({tu1, tu2}, 1280, 720, 1650);
    CHECK(s3.active && s3.reaction == ReactionKind::Fireworks && s3.trigger_id == 1);

    CHECK(trig.update({tu1}, 1280, 720, 3900).trigger_id == 1);
    CHECK(trig.update({tu1, tu2}, 1280, 720, 4200).trigger_id == 1);

    trig.update({}, 1280, 720, 4500);
    trig.update({}, 1280, 720, 5100);
    trig.update({pc1}, 1280, 720, 5200);
    auto s5 = trig.update({pc1}, 1280, 720, 5850);
    CHECK(s5.active && s5.reaction == ReactionKind::Balloons && s5.trigger_id == 2);
}

void test_http_reactions_page_and_trigger_endpoint() {
    // 4. HTTP /reactions page & /api/reactions/trigger endpoint
    ObsServer server;
    ServerConfig scfg;
    scfg.reactions_enabled = true;
    const int port = start_test_server(server, scfg);

    const std::string page = http_request(port, "GET", "/reactions");
    CHECK(page.find("200 OK") != std::string::npos);
    CHECK(page.find("OBS Gesture Reactions") != std::string::npos);
    CHECK(page.find("/api/reactions/events") != std::string::npos);

    const std::string trig_resp = http_request(port, "POST", "/api/reactions/trigger?name=hearts");
    CHECK(trig_resp.find("200 OK") != std::string::npos);
    CHECK(server.take_manual_reaction_request() == ReactionKind::Hearts);

    const std::string bad_resp = http_request(port, "POST", "/api/reactions/trigger?name=invalid");
    CHECK(bad_resp.find("400 Bad Request") != std::string::npos);
    CHECK(bad_resp.ends_with("\r\n\r\n"
                             R"({"ok":false,"error":"invalid_reaction","valid":["thumbs_up","thumbs_down","balloons","confetti","fireworks","rain","hearts","lasers"]})"));

    server.stop();
}

void test_state_machine_hardening_and_edge_cases() {
    // 5. State machine hardening & edge cases
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto td1 = make_thumbs_down(350.0f, 360.0f);
    const auto td2 = make_thumbs_down(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);

    CHECK(detect_reaction_candidate({tu1, pc2}) == detect_reaction_candidate({pc2, tu1}));
    CHECK(detect_reaction_candidate({td1, pc2}) == detect_reaction_candidate({pc2, td1}));
    CHECK(detect_reaction_candidate({tu1, td2}) == detect_reaction_candidate({td2, tu1}));
    CHECK(detect_reaction_candidate({tu1, pc2}) == ReactionKind::ThumbsUp);
    CHECK(detect_reaction_candidate({td1, pc2}) == ReactionKind::ThumbsDown);

    HandLandmarks bad_thumb = make_thumbs_up(350.0f, 360.0f);
    extend_finger(bad_thumb, 17, +14.0f, 95.0f);
    CHECK(classify_hand_pose(bad_thumb) != HandPose::ThumbsUp);
    CHECK(classify_hand_pose(bad_thumb) != HandPose::Fist);

    ReactionConfig cfg2;
    cfg2.hold_ms = 500;
    cfg2.flicker_ms = 250;
    cfg2.cooldown_ms = 1000;
    cfg2.release_ms = 300;
    ReactionTrigger trig2(cfg2);

    trig2.update({tu1, tu2}, 1280, 720, 1000);
    trig2.update({tu1, tu2}, 1280, 720, 1400);
    auto s_flicker = trig2.update({tu1}, 1280, 720, 1550);
    CHECK(!s_flicker.active && s_flicker.trigger_id == 0 && s_flicker.candidate_id == "fireworks");
    auto s_confirm = trig2.update({tu1, tu2}, 1280, 720, 1600);
    CHECK(s_confirm.active && s_confirm.reaction == ReactionKind::Fireworks && s_confirm.trigger_id == 1);

    auto s_after = trig2.update({}, 1280, 720, 1650);
    CHECK(s_after.candidate_id == "none");

    ReactionTrigger trig3(cfg2);
    trig3.update({pc1}, 1280, 720, 100);
    auto sm1 = trig3.trigger_manual(ReactionKind::Hearts, 200);
    CHECK(sm1.active && sm1.reaction == ReactionKind::Hearts && sm1.candidate_id == "none" && sm1.hold_progress == 0.0f);
    auto sm2 = trig3.trigger_manual(ReactionKind::None, 250);
    CHECK(!sm2.active && sm2.reaction == ReactionKind::None && sm2.reaction_id == "none" &&
          sm2.candidate_id == "none" && sm2.hold_progress == 0.0f);

    ReactionConfig cfg0;
    cfg0.hold_ms = 200;
    cfg0.cooldown_ms = 500;
    cfg0.release_ms = 200;
    ReactionTrigger trig0(cfg0);
    trig0.update({pc1}, 1280, 720, -250);
    auto sf0 = trig0.update({pc1}, 1280, 720, -20);
    CHECK(sf0.active && sf0.trigger_id == 1);
    trig0.update({}, 1280, 720, 0);
    trig0.update({}, 1280, 720, 250);
    trig0.update({tu1}, 1280, 720, 500);
    auto sf1 = trig0.update({tu1}, 1280, 720, 750);
    CHECK(sf1.active && sf1.reaction == ReactionKind::ThumbsUp && sf1.trigger_id == 2);

    ReactionState nan_rs{};
    nan_rs.hold_progress = std::numeric_limits<float>::quiet_NaN();
    nan_rs.anchor_x = std::numeric_limits<float>::infinity();
    nan_rs.anchor_y = -std::numeric_limits<float>::infinity();
    const std::string rs_json = reaction_state_to_json(nan_rs);
    CHECK(rs_json.find("nan") == std::string::npos);
    CHECK(rs_json.find("inf") == std::string::npos);
}

void test_open_palm_fist_unknown_aliases_and_heart_rejections() {
    // 6. OpenPalm / Fist / Unknown poses, parse_reaction_name, and two-hand heart false-positive rejection
    const auto palm = make_open_palm(400.0f, 360.0f);
    const auto fist = make_fist(400.0f, 360.0f);
    const auto unk = make_unknown_pose(400.0f, 360.0f);

    CHECK(classify_hand_pose(palm) == HandPose::OpenPalm);
    CHECK(std::string(hand_pose_name(HandPose::OpenPalm)) == "open_palm");
    CHECK(classify_hand_pose(fist) == HandPose::Fist);
    CHECK(std::string(hand_pose_name(HandPose::Fist)) == "fist");
    CHECK(classify_hand_pose(unk) == HandPose::Unknown);
    CHECK(std::string(hand_pose_name(HandPose::Unknown)) == "unknown");

    CHECK(detect_reaction_candidate({palm}) == ReactionKind::None);
    CHECK(detect_reaction_candidate({fist}) == ReactionKind::None);
    CHECK(detect_reaction_candidate({unk}) == ReactionKind::None);
    CHECK(detect_reaction_candidate({palm, fist}) == ReactionKind::None);

    ReactionKind rk = ReactionKind::None;
    CHECK(parse_reaction_name("THUMBS_UP", rk) && rk == ReactionKind::ThumbsUp);
    CHECK(parse_reaction_name("like", rk) && rk == ReactionKind::ThumbsUp);
    CHECK(parse_reaction_name("dislike", rk) && rk == ReactionKind::ThumbsDown);
    CHECK(parse_reaction_name("fireworks", rk) && rk == ReactionKind::Fireworks);
    CHECK(parse_reaction_name("storm", rk) && rk == ReactionKind::Rain);
    CHECK(parse_reaction_name("peace", rk) && rk == ReactionKind::Balloons);
    CHECK(parse_reaction_name("confetti", rk) && rk == ReactionKind::Confetti);
    CHECK(parse_reaction_name("heart", rk) && rk == ReactionKind::Hearts);
    CHECK(parse_reaction_name("rock", rk) && rk == ReactionKind::Lasers);
    CHECK(!parse_reaction_name("", rk));
    CHECK(!parse_reaction_name("none", rk));
    CHECK(!parse_reaction_name("unknown_reaction", rk));

    // Two-hand heart false-positive rejections
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[0].x = 635.0f;
        b.points[0].x = 645.0f;
        CHECK(!is_two_hand_heart(a, b));
    }
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[8].x = 500.0f;
        b.points[8].x = 780.0f;
        CHECK(!is_two_hand_heart(a, b));
    }
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[4].x = 500.0f;
        b.points[4].x = 780.0f;
        CHECK(!is_two_hand_heart(a, b));
    }
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[8].y = 430.0f;
        b.points[8].y = 430.0f;
        a.points[4].y = 330.0f;
        b.points[4].y = 330.0f;
        CHECK(!is_two_hand_heart(a, b));
    }
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[8].x = 610.0f;
        b.points[8].x = 670.0f;
        a.points[6].x = 630.0f;
        b.points[6].x = 650.0f;
        CHECK(!is_two_hand_heart(a, b));
    }
    CHECK(!is_two_hand_heart(make_open_palm(450.0f, 360.0f), make_open_palm(830.0f, 360.0f)));
    CHECK(!is_two_hand_heart(make_fist(450.0f, 360.0f), make_fist(830.0f, 360.0f)));
}

void test_cooldown_duration_flicker_and_json_output() {
    // 7. Cooldown enforcement after release, duration_ms expiry, flicker_ms tolerance vs expiry, and JSON output
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);

    ReactionConfig cfg;
    cfg.hold_ms = 400;
    cfg.cooldown_ms = 2000;
    cfg.duration_ms = 1000;
    cfg.flicker_ms = 250;
    cfg.release_ms = 300;
    ReactionTrigger trig(cfg);

    auto f0 = trig.update({pc1}, 1280, 720, 1000);
    CHECK(!f0.active && f0.candidate_id == "balloons");
    auto f1 = trig.update({pc1}, 1280, 720, 1200);
    CHECK(!f1.active && f1.hold_progress > 0.3f);
    auto f_drop = trig.update({}, 1280, 720, 1350);
    CHECK(!f_drop.active && f_drop.candidate_id == "balloons" && f_drop.hold_progress > 0.8f);
    auto f_fire = trig.update({pc1}, 1280, 720, 1420);
    CHECK(f_fire.active && f_fire.reaction == ReactionKind::Balloons && f_fire.trigger_id == 1);

    CHECK(trig.update({}, 1280, 720, 1500).active);
    auto mid_rel = trig.update({}, 1280, 720, 1850);
    CHECK(mid_rel.active);

    auto cd1 = trig.update({tu1}, 1280, 720, 2000);
    CHECK(cd1.active);
    CHECK(cd1.hold_progress == 0.0f && cd1.trigger_id == 1);

    auto cd2 = trig.update({tu1}, 1280, 720, 2500);
    CHECK(!cd2.active);
    CHECK(cd2.hold_progress == 0.0f && cd2.trigger_id == 1);

    auto cd3 = trig.update({tu1}, 1280, 720, 3300);
    CHECK(!cd3.active && cd3.hold_progress == 0.0f && cd3.trigger_id == 1);

    auto post_cd1 = trig.update({tu1}, 1280, 720, 3500);
    CHECK(!post_cd1.active && post_cd1.candidate_id == "thumbs_up");
    auto post_cd2 = trig.update({tu1}, 1280, 720, 3920);
    CHECK(post_cd2.active && post_cd2.reaction == ReactionKind::ThumbsUp && post_cd2.trigger_id == 2);

    trig.update({}, 1280, 720, 4000);
    trig.update({}, 1280, 720, 4200);
    trig.update({tu1}, 1280, 720, 4250);
    trig.update({}, 1280, 720, 4300);
    trig.update({}, 1280, 720, 4500);
    auto still_locked = trig.update({pc1}, 1280, 720, 6000);
    CHECK(still_locked.hold_progress == 0.0f && still_locked.trigger_id == 2);

    trig.update({}, 1280, 720, 6100);
    trig.update({}, 1280, 720, 6450);

    auto e0 = trig.update({pc1}, 1280, 720, 6500);
    CHECK(e0.candidate_id == "balloons");
    auto e1 = trig.update({pc1}, 1280, 720, 6700);
    CHECK(e1.hold_progress > 0.4f);
    auto e_exp = trig.update({}, 1280, 720, 7000);
    CHECK(e_exp.candidate_id == "none" && e_exp.hold_progress == 0.0f);
    auto e_restart = trig.update({pc1}, 1280, 720, 7050);
    CHECK(!e_restart.active && e_restart.hold_progress == 0.0f);

    auto two_hand_st = trig.update({tu1, pc2}, 1280, 720, 7100);
    const std::string json = reaction_state_to_json(two_hand_st);
    CHECK(json.find("\"enabled\":true") != std::string::npos);
    CHECK(json.find("\"active\":false") != std::string::npos);
    CHECK(json.find("\"reaction\":\"thumbs_up\"") != std::string::npos);
    CHECK(json.find("\"trigger_id\":2") != std::string::npos);
    CHECK(json.find("\"hands\":2") != std::string::npos);
    CHECK(json.find("\"poses\":[\"thumbs_up\",\"peace\"]") != std::string::npos);
    CHECK(json.find("\"candidate\":\"thumbs_up\"") != std::string::npos);
    CHECK(json.find("\"progress\":") != std::string::npos);
    CHECK(json.find("\"anchor\":{\"x\":") != std::string::npos);

    // framed_anchor is the hand's place in the auto-framed picture; without a crop it equals anchor
    ReactionState at;
    at.hands_detected = 1;
    at.anchor_x = 0.75f;
    at.anchor_y = 0.25f;
    CHECK(reaction_state_to_json(at).find("\"anchor\":{\"x\":0.7500,\"y\":0.2500},\"framed_anchor\":{\"x\":0.7500,\"y\":0.2500}") != std::string::npos);
    at.crop = {true, 0.625f, 0.5f, 0.5f, 0.5f};
    CHECK(reaction_state_to_json(at).find("\"anchor\":{\"x\":0.7500,\"y\":0.2500},\"framed_anchor\":{\"x\":0.7500,\"y\":0.0000}") != std::string::npos);
    at.crop = {true, 0.5f, 0.375f, 0.5f, 0.5f};
    CHECK(reaction_state_to_json(at).find("\"framed_anchor\":{\"x\":1.0000,\"y\":0.2500}") != std::string::npos);
    ReactionTrigger framed_trigger;
    framed_trigger.set_crop(at.crop);
    const ReactionState no_hand = framed_trigger.trigger_manual(ReactionKind::ThumbsUp, 100);
    CHECK(no_hand.crop.y == 0.375f && framed_anchor(no_hand) == std::pair(0.5f, 0.5f)); // nowhere to show it but the middle
    CHECK(json.find("\"ts\":7100") != std::string::npos);
    CHECK(json.find("\"seq\":") != std::string::npos);

    // The anchor is the hand that makes the gesture, not the middle between it and an idle one
    const auto palm = make_open_palm(1000.0f, 200.0f);
    for (const auto& hands : {std::vector{tu1, palm}, std::vector{palm, tu1}}) {
        ReactionTrigger beside;
        const auto st = beside.update(hands, 1280, 720, 100);
        CHECK(st.candidate_id == "thumbs_up");
        CHECK(std::abs(st.anchor_x - 350.0f / 1280.0f) < 1e-5f && std::abs(st.anchor_y - 0.5f) < 1e-5f);
    }
    ReactionTrigger together;
    CHECK(std::abs(together.update({pc1, pc2}, 1280, 720, 100).anchor_x - 600.0f / 1280.0f) < 1e-5f);

    HandLandmarks nan_hand = pc1;
    nan_hand.cx = std::numeric_limits<float>::quiet_NaN();
    nan_hand.cy = std::numeric_limits<float>::infinity();
    auto st_nan_anchor = trig.update({nan_hand}, 1280, 720, 7200);
    CHECK(std::isfinite(st_nan_anchor.anchor_x) && std::isfinite(st_nan_anchor.anchor_y));
}

void test_non_finite_landmarks_promotions_and_escaping() {
    // 8. Non-finite hand landmarks fail closed, INT64_MAX timestamp safety, and JSON string escaping
    const float kNaN = std::numeric_limits<float>::quiet_NaN();
    const float kInf = std::numeric_limits<float>::infinity();
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto td1 = make_thumbs_down(350.0f, 360.0f);
    const auto td2 = make_thumbs_down(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);

    for (size_t idx : {size_t{0}, size_t{4}, size_t{8}, size_t{9}, size_t{20}}) {
        HandLandmarks bad_x = tu1;
        bad_x.points[idx].x = kNaN;
        CHECK(classify_hand_pose(bad_x) == HandPose::Unknown);

        HandLandmarks bad_y = pc1;
        bad_y.points[idx].y = kInf;
        CHECK(classify_hand_pose(bad_y) == HandPose::Unknown);
    }

    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[0].x = kNaN;
        CHECK(!is_two_hand_heart(a, b));
        CHECK(detect_reaction_candidate({a}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({a, b}) == ReactionKind::None);
    }
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        b.points[8].y = kNaN;
        CHECK(!is_two_hand_heart(a, b));
        CHECK(detect_reaction_candidate({a, b}) == ReactionKind::None);
    }
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[6].x = kInf;
        CHECK(!is_two_hand_heart(a, b));
        CHECK(detect_reaction_candidate({a, b}) == ReactionKind::None);
    }
    {
        HandLandmarks bad_hand = tu2;
        bad_hand.points[4].y = kNaN;
        CHECK(detect_reaction_candidate({bad_hand}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({tu1, bad_hand}) == ReactionKind::ThumbsUp);
        CHECK(detect_reaction_candidate({bad_hand, tu1}) == ReactionKind::ThumbsUp);
    }
    {
        auto [a, b] = make_two_hand_heart(640.0f, 360.0f);
        a.points[0].x = -3.0e38f;
        b.points[0].x = 3.0e38f;
        CHECK(!is_two_hand_heart(a, b));
    }

    // ThumbsDown -> Rain promotion & brief demotion (<= flicker_ms)
    {
        ReactionConfig pcfg;
        pcfg.hold_ms = 500;
        pcfg.flicker_ms = 250;
        pcfg.cooldown_ms = 1000;
        pcfg.release_ms = 250;
        ReactionTrigger pt(pcfg);

        auto r1 = pt.update({td1}, 1280, 720, 1000);
        CHECK(!r1.active && r1.candidate_id == "thumbs_down");
        auto r2 = pt.update({td1, td2}, 1280, 720, 1200);
        CHECK(!r2.active && r2.candidate_id == "rain" && r2.hold_progress > 0.35f);
        auto r3 = pt.update({td1}, 1280, 720, 1400);
        CHECK(!r3.active && r3.candidate_id == "rain" && r3.trigger_id == 0);
        auto r4 = pt.update({td1}, 1280, 720, 1450);
        CHECK(!r4.active && r4.candidate_id == "rain" && r4.trigger_id == 0);
        auto r5 = pt.update({td1, td2}, 1280, 720, 1520);
        CHECK(r5.active && r5.reaction == ReactionKind::Rain && r5.trigger_id == 1);
    }

    // Balloons -> Confetti promotion & brief demotion (<= flicker_ms)
    {
        ReactionConfig pcfg;
        pcfg.hold_ms = 500;
        pcfg.flicker_ms = 250;
        pcfg.cooldown_ms = 1000;
        pcfg.release_ms = 250;
        ReactionTrigger pt(pcfg);

        auto r1 = pt.update({pc1}, 1280, 720, 2000);
        CHECK(!r1.active && r1.candidate_id == "balloons");
        auto r2 = pt.update({pc1, pc2}, 1280, 720, 2200);
        CHECK(!r2.active && r2.candidate_id == "confetti" && r2.hold_progress > 0.35f);
        auto r3 = pt.update({pc1}, 1280, 720, 2400);
        CHECK(!r3.active && r3.candidate_id == "confetti" && r3.trigger_id == 0);
        auto r4 = pt.update({pc1, pc2}, 1280, 720, 2520);
        CHECK(r4.active && r4.reaction == ReactionKind::Confetti && r4.trigger_id == 1);
    }

    // Demotion > flicker_ms cleanly drops back to 1-hand candidate with fresh hold timer
    {
        ReactionConfig dcfg;
        dcfg.hold_ms = 500;
        dcfg.flicker_ms = 200;
        dcfg.cooldown_ms = 1000;
        ReactionTrigger dt(dcfg);

        auto d1 = dt.update({pc1, pc2}, 1280, 720, 1000);
        CHECK(!d1.active && d1.candidate_id == "confetti");
        auto d2 = dt.update({pc1, pc2}, 1280, 720, 1200);
        CHECK(!d2.active && d2.hold_progress > 0.35f);
        auto d3 = dt.update({pc1}, 1280, 720, 1450);
        CHECK(!d3.active && d3.candidate_id == "balloons" && d3.hold_progress == 0.0f);
        auto d4 = dt.update({pc1}, 1280, 720, 1960);
        CHECK(d4.active && d4.reaction == ReactionKind::Balloons && d4.trigger_id == 1);
    }

    // frame_w <= 0 / frame_h <= 0 safety
    {
        ReactionTrigger ft;
        auto s_ok = ft.update({tu1}, 1280, 720, 1000);
        const float ax0 = s_ok.anchor_x;
        const float ay0 = s_ok.anchor_y;
        auto s_w0 = ft.update({tu1}, 0, 720, 1033);
        CHECK(std::isfinite(s_w0.anchor_x) && std::isfinite(s_w0.anchor_y));
        CHECK(s_w0.anchor_x == ax0 && s_w0.anchor_y == ay0);
        auto s_h0 = ft.update({tu1}, 1280, 0, 1066);
        CHECK(std::isfinite(s_h0.anchor_x) && std::isfinite(s_h0.anchor_y));
        auto s_neg = ft.update({tu1}, -640, -480, 1100);
        CHECK(std::isfinite(s_neg.anchor_x) && std::isfinite(s_neg.anchor_y));
    }

    // Saturated int64 addition near INT64_MAX
    ReactionConfig huge_cfg;
    huge_cfg.hold_ms = std::numeric_limits<int64_t>::max();
    huge_cfg.cooldown_ms = std::numeric_limits<int64_t>::max();
    ReactionTrigger huge_trig(huge_cfg);
    const int64_t near_max = std::numeric_limits<int64_t>::max() - 10;
    auto sm = huge_trig.trigger_manual(ReactionKind::Fireworks, near_max);
    CHECK(sm.active && sm.reaction == ReactionKind::Fireworks);

    // reaction_state_to_json escapes quotes, backslashes, newlines, and control bytes
    ReactionState esc_st{};
    esc_st.reaction_id = "bad\"id\\x";
    esc_st.label = "Line1\nLine2\t\x01";
    esc_st.emoji = "👍";
    esc_st.hand_poses = {"pose\"1", "pose\\2\r"};
    esc_st.candidate_id = "cand\x1f";
    const std::string ej = reaction_state_to_json(esc_st);
    CHECK(ej.find("\"reaction\":\"bad\\\"id\\\\x\"") != std::string::npos);
    CHECK(ej.find("\"label\":\"Line1\\nLine2\\t\\u0001\"") != std::string::npos);
    CHECK(ej.find("\"poses\":[\"pose\\\"1\",\"pose\\\\2\\r\"]") != std::string::npos);
    CHECK(ej.find("\"candidate\":\"cand\\u001f\"") != std::string::npos);
}

void test_pose_rejections_invariance_clamps_and_int64_spans() {
    // 9a-9d. Gesture pose rejections, scale & mirror invariance, clamp bounds / flicker_ms==0, and wide int64 spans
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);

    auto scale_hand = [](const HandLandmarks& src, float cx, float cy, float s) {
        HandLandmarks out = src;
        out.cx = cx + (src.cx - cx) * s;
        out.cy = cy + (src.cy - cy) * s;
        out.size = src.size * s;
        for (auto& p : out.points) {
            p.x = cx + (p.x - cx) * s;
            p.y = cy + (p.y - cy) * s;
        }
        return out;
    };
    auto mirror_hand_x = [](const HandLandmarks& src, float axis_x) {
        HandLandmarks out = src;
        out.cx = 2.0f * axis_x - src.cx;
        for (auto& p : out.points) {
            p.x = 2.0f * axis_x - p.x;
        }
        return out;
    };
    auto invert_hand_y = [](const HandLandmarks& src, float axis_y) {
        HandLandmarks out = src;
        out.cy = 2.0f * axis_y - src.cy;
        for (auto& p : out.points) {
            p.y = 2.0f * axis_y - p.y;
        }
        return out;
    };

    // (a) Pose rejections: closed-V Peace, inverted Peace/RockOn, horizontal thumb -> Fist
    {
        HandLandmarks closed_v = make_base_hand(400.0f, 360.0f);
        extend_finger(closed_v, 5, +10.0f, 98.0f);
        extend_finger(closed_v, 9, -8.0f, 98.0f);
        closed_v.points[8].x = closed_v.points[12].x - 4.0f;
        closed_v.points[8].y = closed_v.points[12].y;
        CHECK(classify_hand_pose(closed_v) != HandPose::Peace);
        CHECK(classify_hand_pose(closed_v) == HandPose::Unknown);

        const HandLandmarks inv_peace = invert_hand_y(make_peace(400.0f, 360.0f), 360.0f);
        CHECK(classify_hand_pose(inv_peace) != HandPose::Peace);
        CHECK(classify_hand_pose(inv_peace) == HandPose::Unknown);

        const HandLandmarks inv_rock = invert_hand_y(make_rock_on(400.0f, 360.0f), 360.0f);
        CHECK(classify_hand_pose(inv_rock) != HandPose::RockOn);
        CHECK(classify_hand_pose(inv_rock) == HandPose::Unknown);

        HandLandmarks horiz_thumb = make_base_hand(400.0f, 360.0f);
        horiz_thumb.points[1] = {376.0f, 370.0f, 0.0f};
        horiz_thumb.points[2] = {346.0f, 366.0f, 0.0f};
        horiz_thumb.points[3] = {310.0f, 364.0f, 0.0f};
        horiz_thumb.points[4] = {270.0f, 362.0f, 0.0f};
        CHECK(classify_hand_pose(horiz_thumb) == HandPose::Fist);
    }

    // (b) Scale invariance (0.5x and 2.5x) and horizontal mirror invariance across all poses & heart
    {
        const std::pair<HandLandmarks, HandPose> cases[] = {
            {make_thumbs_up(400.0f, 360.0f), HandPose::ThumbsUp},
            {make_thumbs_down(400.0f, 360.0f), HandPose::ThumbsDown},
            {make_peace(400.0f, 360.0f), HandPose::Peace},
            {make_rock_on(400.0f, 360.0f), HandPose::RockOn},
            {make_open_palm(400.0f, 360.0f), HandPose::OpenPalm},
            {make_fist(400.0f, 360.0f), HandPose::Fist},
        };
        for (const auto& [h, expected] : cases) {
            for (float s : {0.5f, 2.5f}) {
                CHECK(classify_hand_pose(scale_hand(h, 400.0f, 360.0f, s)) == expected);
            }
            CHECK(classify_hand_pose(mirror_hand_x(h, 400.0f)) == expected);
        }

        const auto [hl0, hr0] = make_two_hand_heart(640.0f, 360.0f);
        for (float s : {0.5f, 2.5f}) {
            CHECK(is_two_hand_heart(scale_hand(hl0, 640.0f, 360.0f, s),
                                    scale_hand(hr0, 640.0f, 360.0f, s)));
        }
        CHECK(is_two_hand_heart(mirror_hand_x(hl0, 640.0f), mirror_hand_x(hr0, 640.0f)));
        CHECK(detect_reaction_candidate({mirror_hand_x(hl0, 640.0f), mirror_hand_x(hr0, 640.0f)}) ==
              ReactionKind::Hearts);
    }

    // (c) ReactionTrigger constructor clamp bounds & flicker_ms == 0
    {
        ReactionConfig lo;
        lo.hold_ms = 150;
        lo.cooldown_ms = 500;
        lo.duration_ms = 0;
        lo.flicker_ms = -50;
        lo.release_ms = 0;
        ReactionTrigger t_lo(lo);

        CHECK(!t_lo.update({pc1}, 1280, 720, 1000).active);
        CHECK(!t_lo.update({pc1}, 1280, 720, 1140).active);
        auto drop1 = t_lo.update({}, 1280, 720, 1141);
        CHECK(drop1.candidate_id == "none" && drop1.hold_progress == 0.0f);

        CHECK(t_lo.update({tu1, tu2}, 1280, 720, 1200).candidate_id == "fireworks");
        auto dem1 = t_lo.update({tu1}, 1280, 720, 1201);
        CHECK(!dem1.active && dem1.candidate_id == "thumbs_up" && dem1.hold_progress == 0.0f);
        auto fire_lo = t_lo.update({tu1}, 1280, 720, 1351);
        CHECK(fire_lo.active && fire_lo.reaction == ReactionKind::ThumbsUp && fire_lo.trigger_id == 1);

        CHECK(t_lo.update({}, 1280, 720, 1400).active);
        CHECK(t_lo.update({}, 1280, 720, 1499).active);
        CHECK(t_lo.update({}, 1280, 720, 1500).active);
        auto in_cd = t_lo.update({pc1}, 1280, 720, 1850);
        CHECK(in_cd.active && in_cd.hold_progress == 0.0f);
        auto after_cd = t_lo.update({pc1}, 1280, 720, 1851);
        CHECK(!after_cd.active && after_cd.candidate_id == "balloons");

        ReactionConfig hi;
        hi.hold_ms = 3000;
        hi.cooldown_ms = 15000;
        hi.duration_ms = 99999;
        hi.flicker_ms = 99999;
        hi.release_ms = 99999;
        ReactionTrigger t_hi(hi);
        CHECK(!t_hi.update({pc1}, 1280, 720, 1000).active);
        CHECK(t_hi.update({}, 1280, 720, 1800).candidate_id == "balloons");
        CHECK(t_hi.update({}, 1280, 720, 1801).candidate_id == "none");
        CHECK(!t_hi.update({pc1}, 1280, 720, 2000).active);
        CHECK(!t_hi.update({pc1}, 1280, 720, 4999).active);
        auto fire_hi = t_hi.update({pc1}, 1280, 720, 5000);
        CHECK(fire_hi.active && fire_hi.trigger_id == 1);
        CHECK(t_hi.update({}, 1280, 720, 14999).active);
        CHECK(!t_hi.update({}, 1280, 720, 15000).active);
        CHECK(t_hi.update({}, 1280, 720, 18000).candidate_id == "none");
        CHECK(t_hi.update({tu1}, 1280, 720, 19999).hold_progress == 0.0f);
        CHECK(t_hi.update({tu1}, 1280, 720, 20000).candidate_id == "thumbs_up");
    }

    // (d) Wide signed int64 timestamp spans across all ReactionTrigger branches (UBSan clean)
    {
        constexpr int64_t kI64Min = std::numeric_limits<int64_t>::min();
        constexpr int64_t kI64Max = std::numeric_limits<int64_t>::max();
        ReactionConfig scfg;
        scfg.hold_ms = 500;
        scfg.flicker_ms = 200;
        scfg.release_ms = 300;
        scfg.cooldown_ms = 1000;
        ReactionTrigger st(scfg);

        auto r1 = st.update({tu1, tu2}, 1280, 720, kI64Min);
        CHECK(r1.candidate_id == "fireworks");
        auto r2 = st.update({}, 1280, 720, kI64Max);
        CHECK(r2.candidate_id == "none" && std::isfinite(r2.hold_progress));

        ReactionTrigger st_demote(scfg);
        auto r3 = st_demote.update({tu1, tu2}, 1280, 720, kI64Min);
        CHECK(r3.candidate_id == "fireworks");
        auto r4 = st_demote.update({tu1}, 1280, 720, kI64Max);
        CHECK(r4.candidate_id == "thumbs_up" && std::isfinite(r4.hold_progress));

        ReactionTrigger st2(scfg);
        st2.update({pc1}, 1280, 720, kI64Min);
        auto r5 = st2.update({pc1}, 1280, 720, kI64Max);
        CHECK(r5.active && r5.trigger_id == 1);

        ReactionTrigger st3(scfg);
        st3.update({pc1}, 1280, 720, kI64Min);
        CHECK(st3.update({pc1}, 1280, 720, kI64Min + 600).active);
        st3.update({}, 1280, 720, kI64Min + 700);
        auto r6 = st3.update({}, 1280, 720, kI64Max);
        CHECK(std::isfinite(r6.hold_progress));
    }
}

void test_overlap_band_overflow_guards_and_manual_cooldown() {
    // 9e-9f. Overlap-band mutual exclusion, float32 overflow guards, trigger_manual cooldown monotonicity,
    //        3-hand update(), and collapsed / huge-coordinate (+/-3e38f) fail-closed tests
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);
    const auto rk1 = make_rock_on(350.0f, 360.0f);
    const auto [hl, hr] = make_two_hand_heart(640.0f, 360.0f);

    HandLandmarks overlap_peace = make_peace(400.0f, 360.0f);
    make_overlap_finger(overlap_peace, 13);
    make_overlap_finger(overlap_peace, 17);
    CHECK(classify_hand_pose(overlap_peace) == HandPose::OpenPalm);

    HandLandmarks overlap_rock = make_rock_on(400.0f, 360.0f);
    make_overlap_finger(overlap_rock, 9);
    make_overlap_finger(overlap_rock, 13);
    CHECK(classify_hand_pose(overlap_rock) == HandPose::OpenPalm);

    auto huge_scale = [](const HandLandmarks& src, float factor) {
        HandLandmarks out = src;
        for (auto& p : out.points) {
            p.x = (p.x - 400.0f) * factor;
            p.y = (p.y - 360.0f) * factor;
        }
        return out;
    };
    CHECK(classify_hand_pose(huge_scale(make_peace(400.0f, 360.0f), 1e20f)) == HandPose::Peace);
    CHECK(classify_hand_pose(huge_scale(make_thumbs_up(400.0f, 360.0f), 1e20f)) == HandPose::ThumbsUp);
    CHECK(classify_hand_pose(huge_scale(make_rock_on(400.0f, 360.0f), 1e20f)) == HandPose::RockOn);

    {
        auto [ha, hb] = make_two_hand_heart(640.0f, 360.0f);
        ha.points[8].y = -2.5e38f;
        hb.points[8].y = -2.5e38f;
        ha.points[4].y = +2.5e38f;
        hb.points[4].y = +2.5e38f;
        CHECK(!is_two_hand_heart(ha, hb));
    }

    ReactionConfig raw_cfg;
    raw_cfg.hold_ms = -1;
    raw_cfg.cooldown_ms = kMaxReactionCooldownMs + 1;
    raw_cfg.duration_ms = 100;
    raw_cfg.flicker_ms = -5;
    raw_cfg.release_ms = 99999;
    ReactionTrigger cfg_trig(raw_cfg);
    CHECK(cfg_trig.config().hold_ms == 0);
    CHECK(cfg_trig.config().cooldown_ms == kMaxReactionCooldownMs);
    CHECK(cfg_trig.config().duration_ms == 500);
    CHECK(cfg_trig.config().flicker_ms == 0);
    CHECK(cfg_trig.config().release_ms == 3000);

    // trigger_manual() must NEVER shorten an active gesture cooldown
    ReactionConfig cd_cfg;
    cd_cfg.hold_ms = 300;
    cd_cfg.cooldown_ms = 4000;
    cd_cfg.duration_ms = 1000;
    cd_cfg.release_ms = 200;
    ReactionTrigger cd_trig(cd_cfg);

    CHECK(!cd_trig.update({pc1}, 1280, 720, 1000).active);
    auto gf = cd_trig.update({pc1}, 1280, 720, 1300);
    CHECK(gf.active && gf.trigger_id == 1);
    cd_trig.update({}, 1280, 720, 1400);
    cd_trig.update({}, 1280, 720, 1650);
    auto mf = cd_trig.trigger_manual(ReactionKind::Hearts, 1700);
    CHECK(mf.active && mf.reaction == ReactionKind::Hearts && mf.trigger_id == 2);
    auto blocked = cd_trig.update({tu1}, 1280, 720, 4000);
    CHECK(blocked.hold_progress == 0.0f && blocked.trigger_id == 2);
    auto unblocked = cd_trig.update({tu1}, 1280, 720, 5300);
    CHECK(unblocked.candidate_id == "thumbs_up");
    auto gf2 = cd_trig.update({tu1}, 1280, 720, 5600);
    CHECK(gf2.active && gf2.reaction == ReactionKind::ThumbsUp && gf2.trigger_id == 3);

    ReactionTrigger neg_trig(cd_cfg);
    auto nm = neg_trig.trigger_manual(ReactionKind::Hearts, -5000);
    CHECK(nm.active && nm.trigger_id == 1);
    auto n_arm = neg_trig.update({tu1}, 1280, 720, -2900);
    CHECK(n_arm.candidate_id == "thumbs_up");
    auto n_fire = neg_trig.update({tu1}, 1280, 720, -2600);
    CHECK(n_fire.active && n_fire.reaction == ReactionKind::ThumbsUp && n_fire.trigger_id == 2);

    // 3-finger overlap-band cases must NEVER false-trigger Peace, RockOn, or ThumbsUp
    {
        HandLandmarks three_plus_ov = make_open_palm(400.0f, 360.0f);
        make_overlap_finger(three_plus_ov, 17);
        CHECK(classify_hand_pose(three_plus_ov) == HandPose::OpenPalm);
        CHECK(detect_reaction_candidate({three_plus_ov}) == ReactionKind::None);

        HandLandmarks peace_3f = make_peace(400.0f, 360.0f);
        make_overlap_finger(peace_3f, 13);
        CHECK(classify_hand_pose(peace_3f) == HandPose::Unknown);
        CHECK(detect_reaction_candidate({peace_3f}) == ReactionKind::None);

        HandLandmarks rock_3f = make_rock_on(400.0f, 360.0f);
        make_overlap_finger(rock_3f, 9);
        CHECK(classify_hand_pose(rock_3f) == HandPose::Unknown);
        CHECK(detect_reaction_candidate({rock_3f}) == ReactionKind::None);

        HandLandmarks thumb_ov = make_thumbs_up(400.0f, 360.0f);
        make_overlap_finger(thumb_ov, 13);
        CHECK(classify_hand_pose(thumb_ov) == HandPose::Unknown);
        CHECK(detect_reaction_candidate({thumb_ov}) == ReactionKind::None);
    }

    // trigger_manual() duration expiry and exact half-cooldown boundary
    {
        ReactionConfig mcfg;
        mcfg.hold_ms = 300;
        mcfg.cooldown_ms = 4000;
        mcfg.duration_ms = 1200;
        mcfg.release_ms = 200;
        ReactionTrigger mtrig(mcfg);

        auto m0 = mtrig.trigger_manual(ReactionKind::Lasers, 1000);
        CHECK(m0.active && m0.reaction == ReactionKind::Lasers && m0.trigger_id == 1);

        CHECK(mtrig.update({}, 1280, 720, 2199).active);
        CHECK(!mtrig.update({}, 1280, 720, 2200).active);

        auto m_cd = mtrig.update({tu1}, 1280, 720, 2999);
        CHECK(!m_cd.active && m_cd.hold_progress == 0.0f && m_cd.trigger_id == 1);

        auto m_unblock = mtrig.update({tu1}, 1280, 720, 3000);
        CHECK(!m_unblock.active && m_unblock.candidate_id == "thumbs_up");
        auto m_fire = mtrig.update({tu1}, 1280, 720, 3300);
        CHECK(m_fire.active && m_fire.reaction == ReactionKind::ThumbsUp && m_fire.trigger_id == 2);
    }

    // 3-hand detect_reaction_candidate() and ReactionTrigger::update()
    {
        CHECK(detect_reaction_candidate({tu1, tu2, pc1}) == ReactionKind::Fireworks);
        CHECK(detect_reaction_candidate({hl, hr, pc1}) == ReactionKind::Hearts);

        ReactionConfig c3;
        c3.hold_ms = 300;
        c3.cooldown_ms = 1000;
        ReactionTrigger t3(c3);

        auto s3_mix = t3.update({tu1, pc2, rk1}, 1280, 720, 1000);
        CHECK(s3_mix.hands_detected == 3);
        CHECK(s3_mix.hand_poses.size() == 3);
        CHECK(s3_mix.hand_poses[0] == "thumbs_up" &&
              s3_mix.hand_poses[1] == "peace" &&
              s3_mix.hand_poses[2] == "rock_on");
        CHECK(std::isfinite(s3_mix.anchor_x) && s3_mix.anchor_x >= 0.05f && s3_mix.anchor_x <= 0.95f);
        CHECK(std::isfinite(s3_mix.anchor_y) && s3_mix.anchor_y >= 0.05f && s3_mix.anchor_y <= 0.95f);
        const std::string j3 = reaction_state_to_json(s3_mix);
        CHECK(j3.find("\"hands\":3") != std::string::npos);
        CHECK(j3.find("\"poses\":[\"thumbs_up\",\"peace\",\"rock_on\"]") != std::string::npos);

        CHECK(t3.update({tu1, tu2, pc1}, 1280, 720, 2000).candidate_id == "fireworks");
        auto s3_fire = t3.update({tu1, tu2, pc1}, 1280, 720, 2320);
        CHECK(s3_fire.active && s3_fire.reaction == ReactionKind::Fireworks && s3_fire.hands_detected == 3);
    }

    // Collapsed hands (all 21 points identical) and huge coordinates (+/-3e38f) fail closed
    {
        HandLandmarks collapsed{};
        collapsed.palm_score = 0.95f;
        collapsed.landmark_score = 0.95f;
        collapsed.cx = 400.0f;
        collapsed.cy = 360.0f;
        collapsed.size = 0.0f;
        for (auto& p : collapsed.points) {
            p = {400.0f, 360.0f, 0.0f};
        }
        CHECK(classify_hand_pose(collapsed) == HandPose::Fist);
        CHECK(detect_reaction_candidate({collapsed}) == ReactionKind::None);
        HandLandmarks collapsed_r = collapsed;
        for (auto& p : collapsed_r.points) p.x = 700.0f;
        CHECK(!is_two_hand_heart(collapsed, collapsed_r));
        CHECK(detect_reaction_candidate({collapsed, collapsed_r}) == ReactionKind::None);

        HandLandmarks huge_h = make_peace(400.0f, 360.0f);
        huge_h.cx = 3e38f;
        huge_h.cy = -3e38f;
        for (size_t i = 0; i < huge_h.points.size(); ++i) {
            huge_h.points[i].x = (i % 2 == 0) ? -3e38f : 3e38f;
            huge_h.points[i].y = (i % 3 == 0) ? 3e38f : -3e38f;
        }
        const HandPose hp = classify_hand_pose(huge_h);
        CHECK(hp != HandPose::Peace && hp != HandPose::RockOn &&
              hp != HandPose::ThumbsUp && hp != HandPose::ThumbsDown);
        CHECK(detect_reaction_candidate({huge_h}) == ReactionKind::None);
        CHECK(!is_two_hand_heart(huge_h, huge_h));

        ReactionTrigger t_fail;
        auto sf = t_fail.update({collapsed, huge_h}, 1280, 720, 1000);
        CHECK(!sf.active && sf.candidate_id == "none");
        CHECK(std::isfinite(sf.anchor_x) && sf.anchor_x >= 0.05f && sf.anchor_x <= 0.95f);
        CHECK(std::isfinite(sf.anchor_y) && sf.anchor_y >= 0.05f && sf.anchor_y <= 0.95f);
        const std::string jf = reaction_state_to_json(sf);
        CHECK(jf.find("nan") == std::string::npos && jf.find("inf") == std::string::npos);
    }
}

void test_monotonic_backwards_timestamp_guard() {
    // 9g. Monotonic last_ms_ guard: backwards timestamps never rewind pending_last_seen_ms_,
    //     wipe an active pending hold, or mutate cooldown / release state
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);

    ReactionConfig mcfg;
    mcfg.hold_ms = 600;
    mcfg.flicker_ms = 200;
    mcfg.cooldown_ms = 2000;
    mcfg.duration_ms = 1500;
    mcfg.release_ms = 300;
    ReactionTrigger mt(mcfg);

    CHECK(mt.update({tu1}, 1280, 720, 1000).candidate_id == "thumbs_up");
    auto mh = mt.update({tu1}, 1280, 720, 1420);
    CHECK(mh.candidate_id == "thumbs_up" && mh.hold_progress > 0.6f);
    CHECK(mh.hands_detected == 1 && mh.hand_poses.size() == 1 && mh.hand_poses[0] == "thumbs_up");
    CHECK(mh.timestamp_ms == 1420);

    auto check_backwards_preserved = [](const ReactionState& actual, const ReactionState& expected) {
        CHECK(actual.candidate_id == expected.candidate_id);
        CHECK(actual.hold_progress == expected.hold_progress);
        CHECK(actual.timestamp_ms == expected.timestamp_ms);
        CHECK(actual.seq == expected.seq);
        CHECK(actual.hands_detected == expected.hands_detected);
        CHECK(actual.hand_poses == expected.hand_poses);
        CHECK(actual.anchor_x == expected.anchor_x);
        CHECK(actual.anchor_y == expected.anchor_y);
    };

    check_backwards_preserved(mt.update({tu1}, 1280, 720, 900), mh);
    check_backwards_preserved(mt.update({pc2}, 1280, 720, 950), mh);
    check_backwards_preserved(mt.update({pc1, pc2}, 1280, 720, 960), mh);
    check_backwards_preserved(mt.update({}, 1280, 720, 980), mh);

    auto mdrop = mt.update({}, 1280, 720, 1550);
    CHECK(mdrop.candidate_id == "thumbs_up");

    auto mfire = mt.update({tu1}, 1280, 720, 1620);
    CHECK(mfire.active && mfire.reaction == ReactionKind::ThumbsUp && mfire.trigger_id == 1);

    auto m_rel_start = mt.update({}, 1280, 720, 1700);
    auto mb_rel = mt.update({pc2}, 1280, 720, 1200);
    CHECK(mb_rel.active && mb_rel.trigger_id == 1);
    check_backwards_preserved(mb_rel, m_rel_start);

    auto m_rel_done = mt.update({}, 1280, 720, 2000);
    auto mb_cd = mt.update({pc1, pc2}, 1280, 720, 500);
    CHECK(mb_cd.hold_progress == 0.0f && mb_cd.trigger_id == 1);
    check_backwards_preserved(mb_cd, m_rel_done);

    CHECK(mt.update({pc1}, 1280, 720, 3600).hold_progress == 0.0f);
    CHECK(mt.update({pc1}, 1280, 720, 3620).candidate_id == "balloons");
    auto mfire2 = mt.update({pc1}, 1280, 720, 4220);
    CHECK(mfire2.active && mfire2.reaction == ReactionKind::Balloons && mfire2.trigger_id == 2);

    ReactionTrigger mt2(mcfg);
    CHECK(mt2.update({tu1, tu2}, 1280, 720, 5000).candidate_id == "fireworks");
    auto m_two = mt2.update({tu1, tu2}, 1280, 720, 5350);
    CHECK(m_two.candidate_id == "fireworks" && m_two.hands_detected == 2);
    auto mb_dem = mt2.update({tu1}, 1280, 720, 4800);
    CHECK(!mb_dem.active);
    check_backwards_preserved(mb_dem, m_two);
    auto mf_flick = mt2.update({tu1}, 1280, 720, 5500);
    CHECK(!mf_flick.active && mf_flick.candidate_id == "fireworks");
    auto mf_fire = mt2.update({tu1, tu2}, 1280, 720, 5650);
    CHECK(mf_fire.active && mf_fire.reaction == ReactionKind::Fireworks && mf_fire.trigger_id == 1);
}

void test_expire_active_lifecycle() {
    // 10. ReactionTrigger::expire_active(): zero-inference expiry, backwards-ts guard, and idempotency
    const auto pc1 = make_peace(350.0f, 360.0f);

    ReactionConfig ecfg;
    ecfg.hold_ms = 300;
    ecfg.cooldown_ms = 2000;
    ecfg.duration_ms = 1000;
    ecfg.release_ms = 200;
    ReactionTrigger et(ecfg);

    CHECK(!et.expire_active(1000));
    CHECK(!et.state().active && et.state().seq == 0 && et.state().timestamp_ms == 0);

    CHECK(!et.update({pc1}, 1280, 720, 1000).active);
    const auto fired = et.update({pc1}, 1280, 720, 1300);
    CHECK(fired.active && fired.reaction == ReactionKind::Balloons && fired.trigger_id == 1);
    const uint64_t seq_fired = fired.seq;

    CHECK(!et.expire_active(1200));
    CHECK(et.state().active && et.state().seq == seq_fired && et.state().timestamp_ms == 1300);
    CHECK(!et.expire_active(2299));
    CHECK(et.state().active && et.state().seq == seq_fired && et.state().timestamp_ms == 1300);

    CHECK(et.expire_active(2300));
    CHECK(!et.state().active);
    CHECK(et.state().timestamp_ms == 2300);
    CHECK(et.state().seq == seq_fired + 1);
    CHECK(et.state().reaction == ReactionKind::Balloons && et.state().trigger_id == 1);

    CHECK(!et.expire_active(2300));
    CHECK(!et.expire_active(3000));
    CHECK(et.state().seq == seq_fired + 1 && et.state().timestamp_ms == 2300);

    ReactionTrigger mt(ecfg);
    const auto man = mt.trigger_manual(ReactionKind::Hearts, 5000);
    CHECK(man.active && man.reaction == ReactionKind::Hearts && man.trigger_id == 1);
    const uint64_t man_seq = man.seq;
    CHECK(!mt.expire_active(5999));
    CHECK(mt.state().active && mt.state().seq == man_seq);
    CHECK(mt.expire_active(6000));
    CHECK(!mt.state().active && mt.state().timestamp_ms == 6000 && mt.state().seq == man_seq + 1);
    CHECK(!mt.expire_active(6500));
    CHECK(mt.state().seq == man_seq + 1);

    ReactionTrigger bt(ecfg);
    bt.update({}, 1280, 720, 5000);
    const auto bm = bt.trigger_manual(ReactionKind::Lasers, 1000);
    CHECK(bm.active && bm.timestamp_ms == 5000);
    const uint64_t bm_seq = bm.seq;
    CHECK(!bt.expire_active(2500));
    CHECK(!bt.expire_active(5000));
    CHECK(!bt.expire_active(5999));
    CHECK(bt.state().active && bt.state().seq == bm_seq && bt.state().timestamp_ms == 5000);
    CHECK(bt.expire_active(6000));
    CHECK(!bt.state().active && bt.state().seq == bm_seq + 1 && bt.state().timestamp_ms == 6000);

    ReactionTrigger neg_et(ecfg);
    const auto nm = neg_et.trigger_manual(ReactionKind::Rain, -5000);
    CHECK(nm.active && nm.timestamp_ms == -5000);
    CHECK(!neg_et.expire_active(-4001));
    CHECK(neg_et.expire_active(-4000));
    CHECK(!neg_et.state().active && neg_et.state().timestamp_ms == -4000);

    ReactionTrigger max_et(ecfg);
    const int64_t near_max = std::numeric_limits<int64_t>::max() - 10;
    CHECK(max_et.trigger_manual(ReactionKind::Confetti, near_max).active);
    CHECK(!max_et.expire_active(std::numeric_limits<int64_t>::max() - 1));
    CHECK(max_et.expire_active(std::numeric_limits<int64_t>::max()));
    CHECK(!max_et.state().active);
}

void test_mid_hold_switching_lasers_hearts_and_metadata_parity() {
    // 11. Direct unrelated mid-hold switching, 1-hand RockOn (None) + 2-hand Lasers flicker vs expiry,
    //     update()-driven Lasers & Hearts firing, and full label/emoji/alias parity
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto rk1 = make_rock_on(350.0f, 360.0f);
    const auto rk2 = make_rock_on(850.0f, 360.0f);
    const auto [hl, hr] = make_two_hand_heart(640.0f, 360.0f);

    ReactionConfig cfg;
    cfg.hold_ms = 600;
    cfg.flicker_ms = 250;
    cfg.cooldown_ms = 1500;
    cfg.duration_ms = 1200;
    cfg.release_ms = 250;

    // (a) Direct mid-hold switching between unrelated gestures (ThumbsUp -> Balloons) restarts hold timer
    {
        ReactionTrigger sw(cfg);
        auto s0 = sw.update({tu1}, 1280, 720, 1000);
        CHECK(!s0.active && s0.candidate_id == "thumbs_up" && s0.hold_progress == 0.0f);
        auto s1 = sw.update({tu1}, 1280, 720, 1400);
        CHECK(!s1.active && s1.candidate_id == "thumbs_up" && s1.hold_progress > 0.6f);

        auto s2 = sw.update({pc1}, 1280, 720, 1450);
        CHECK(!s2.active && s2.candidate_id == "balloons" && s2.hold_progress == 0.0f);

        auto s3 = sw.update({pc1}, 1280, 720, 1950);
        CHECK(!s3.active && s3.candidate_id == "balloons" && s3.trigger_id == 0);

        auto s4 = sw.update({pc1}, 1280, 720, 2050);
        CHECK(s4.active && s4.reaction == ReactionKind::Balloons && s4.trigger_id == 1);
        CHECK(s4.reaction_id == "balloons" && s4.label == "Balloons" && s4.emoji == "🎈");
    }

    // (b) Single-hand RockOn (None) + 2-hand Lasers -> 1-hand RockOn flicker tolerance vs expiry
    {
        CHECK(detect_reaction_candidate({rk1}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({rk2}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({rk1, rk2}) == ReactionKind::Lasers);

        ReactionTrigger t_lasers(cfg);
        auto l0 = t_lasers.update({rk1}, 1280, 720, 900);
        CHECK(!l0.active && l0.candidate_id == "none" && l0.hands_detected == 1 &&
              l0.hand_poses.size() == 1 && l0.hand_poses[0] == "rock_on");

        auto l1 = t_lasers.update({rk1, rk2}, 1280, 720, 1000);
        CHECK(!l1.active && l1.candidate_id == "lasers" && l1.hold_progress == 0.0f);
        auto l2 = t_lasers.update({rk1, rk2}, 1280, 720, 1450);
        CHECK(!l2.active && l2.candidate_id == "lasers" && l2.hold_progress > 0.7f);

        auto l_flick = t_lasers.update({rk1}, 1280, 720, 1650);
        CHECK(!l_flick.active && l_flick.trigger_id == 0 && l_flick.candidate_id == "lasers");
        CHECK(l_flick.hands_detected == 1 && l_flick.hand_poses.size() == 1 &&
              l_flick.hand_poses[0] == "rock_on");

        auto l_fire = t_lasers.update({rk1, rk2}, 1280, 720, 1680);
        CHECK(l_fire.active && l_fire.reaction == ReactionKind::Lasers && l_fire.trigger_id == 1);
        CHECK(l_fire.reaction_id == "lasers" && l_fire.label == "Lasers" && l_fire.emoji == "🤘");

        ReactionTrigger t_lexp(cfg);
        CHECK(t_lexp.update({rk1, rk2}, 1280, 720, 1000).candidate_id == "lasers");
        CHECK(t_lexp.update({rk1, rk2}, 1280, 720, 1300).hold_progress > 0.45f);
        auto l_exp = t_lexp.update({rk1}, 1280, 720, 1551);
        CHECK(!l_exp.active && l_exp.candidate_id == "none" && l_exp.hold_progress == 0.0f);
        CHECK(l_exp.hands_detected == 1 && l_exp.hand_poses[0] == "rock_on");

        auto l_re = t_lexp.update({rk1, rk2}, 1280, 720, 1600);
        CHECK(!l_re.active && l_re.candidate_id == "lasers" && l_re.hold_progress == 0.0f);
        CHECK(!t_lexp.update({rk1, rk2}, 1280, 720, 2199).active);
        auto l_re_fire = t_lexp.update({rk1, rk2}, 1280, 720, 2200);
        CHECK(l_re_fire.active && l_re_fire.reaction == ReactionKind::Lasers && l_re_fire.trigger_id == 1);
    }

    // (c) update()-driven Hearts firing (with mid-hold 1-hand flicker tolerance & expiry)
    {
        ReactionTrigger t_hearts(cfg);
        auto h0 = t_hearts.update({hl, hr}, 1280, 720, 1000);
        CHECK(!h0.active && h0.candidate_id == "hearts" && h0.hold_progress == 0.0f);
        auto h1 = t_hearts.update({hl, hr}, 1280, 720, 1400);
        CHECK(!h1.active && h1.candidate_id == "hearts" && h1.hold_progress > 0.5f);
        auto h_flick = t_hearts.update({hl}, 1280, 720, 1550);
        CHECK(!h_flick.active && h_flick.candidate_id == "hearts" && h_flick.trigger_id == 0);
        auto h_fire = t_hearts.update({hl, hr}, 1280, 720, 1620);
        CHECK(h_fire.active && h_fire.reaction == ReactionKind::Hearts && h_fire.trigger_id == 1);
        CHECK(h_fire.reaction_id == "hearts" && h_fire.label == "Hearts" && h_fire.emoji == "❤️");

        ReactionTrigger t_hexp(cfg);
        CHECK(t_hexp.update({hl, hr}, 1280, 720, 2000).candidate_id == "hearts");
        CHECK(t_hexp.update({hl, hr}, 1280, 720, 2300).hold_progress > 0.45f);
        auto h_exp = t_hexp.update({hl}, 1280, 720, 2551);
        CHECK(!h_exp.active && h_exp.candidate_id == "none" && h_exp.hold_progress == 0.0f);
    }

    // (d) Complete reaction_id_str() / reaction_label_str() / reaction_emoji_str() / parse_reaction_name() parity
    {
        struct ReactionMeta {
            ReactionKind kind;
            const char* id;
            const char* label;
            const char* emoji;
        };
        const ReactionMeta table[] = {
            {ReactionKind::None, "none", "", ""},
            {ReactionKind::ThumbsUp, "thumbs_up", "Thumbs Up", "👍"},
            {ReactionKind::ThumbsDown, "thumbs_down", "Thumbs Down", "👎"},
            {ReactionKind::Fireworks, "fireworks", "Fireworks", "🎆"},
            {ReactionKind::Rain, "rain", "Rain", "🌧️"},
            {ReactionKind::Balloons, "balloons", "Balloons", "🎈"},
            {ReactionKind::Confetti, "confetti", "Confetti", "🎉"},
            {ReactionKind::Hearts, "hearts", "Hearts", "❤️"},
            {ReactionKind::Lasers, "lasers", "Lasers", "🤘"},
        };
        for (const auto& m : table) {
            CHECK(std::string(reaction_id_str(m.kind)) == m.id);
            CHECK(std::string(reaction_label_str(m.kind)) == m.label);
            CHECK(std::string(reaction_emoji_str(m.kind)) == m.emoji);
            ReactionKind parsed = ReactionKind::None;
            if (m.kind == ReactionKind::None) {
                CHECK(!parse_reaction_name(m.id, parsed));
            } else {
                CHECK(parse_reaction_name(m.id, parsed) && parsed == m.kind);
            }
        }
        const auto out_of_range = static_cast<ReactionKind>(99);
        CHECK(std::string(reaction_id_str(out_of_range)) == "none");
        CHECK(std::string(reaction_label_str(out_of_range)).empty());
        CHECK(std::string(reaction_emoji_str(out_of_range)).empty());

        const std::pair<const char*, ReactionKind> aliases[] = {
            {"thumbs_up", ReactionKind::ThumbsUp},
            {"thumbsup", ReactionKind::ThumbsUp},
            {"ThumbsUp", ReactionKind::ThumbsUp},
            {"like", ReactionKind::ThumbsUp},
            {"LIKE", ReactionKind::ThumbsUp},
            {"thumbs_down", ReactionKind::ThumbsDown},
            {"thumbsdown", ReactionKind::ThumbsDown},
            {"ThumbsDown", ReactionKind::ThumbsDown},
            {"dislike", ReactionKind::ThumbsDown},
            {"DISLIKE", ReactionKind::ThumbsDown},
            {"fireworks", ReactionKind::Fireworks},
            {"FiReWoRkS", ReactionKind::Fireworks},
            {"rain", ReactionKind::Rain},
            {"storm", ReactionKind::Rain},
            {"StOrM", ReactionKind::Rain},
            {"balloons", ReactionKind::Balloons},
            {"peace", ReactionKind::Balloons},
            {"PEACE", ReactionKind::Balloons},
            {"confetti", ReactionKind::Confetti},
            {"CONFETTI", ReactionKind::Confetti},
            {"hearts", ReactionKind::Hearts},
            {"heart", ReactionKind::Hearts},
            {"HeArT", ReactionKind::Hearts},
            {"lasers", ReactionKind::Lasers},
            {"laser", ReactionKind::Lasers},
            {"LASER", ReactionKind::Lasers},
            {"rock", ReactionKind::Lasers},
            {"RoCk", ReactionKind::Lasers},
        };
        for (const auto& [alias, expected] : aliases) {
            ReactionKind parsed = ReactionKind::None;
            CHECK(parse_reaction_name(alias, parsed));
            CHECK(parsed == expected);
        }

        for (const char* invalid : {"", "none", "NONE", "thumbs up", " lasers ", "hearts!", "unknown"}) {
            ReactionKind sentinel = ReactionKind::Confetti;
            CHECK(!parse_reaction_name(invalid, sentinel));
            CHECK(sentinel == ReactionKind::Confetti);
        }
    }
}

void test_trigger_manual_normalization_and_watermark() {
    // 12. trigger_manual() enum normalization & monotonic timestamp watermark
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);

    ReactionConfig cfg;
    cfg.hold_ms = 300;
    cfg.cooldown_ms = 2000;
    cfg.duration_ms = 1000;
    cfg.release_ms = 200;

    // (a) Out-of-range enum values normalize to ReactionKind::None (inactive, no trigger_id bump)
    {
        ReactionTrigger trig(cfg);
        const auto bad_pos = trig.trigger_manual(static_cast<ReactionKind>(99), 1000);
        CHECK(!bad_pos.active);
        CHECK(bad_pos.reaction == ReactionKind::None);
        CHECK(bad_pos.reaction_id == "none");
        CHECK(bad_pos.label.empty() && bad_pos.emoji.empty());
        CHECK(bad_pos.trigger_id == 0 && bad_pos.seq == 1 && bad_pos.timestamp_ms == 1000);

        const auto bad_neg = trig.trigger_manual(static_cast<ReactionKind>(-1), 1100);
        CHECK(!bad_neg.active && bad_neg.reaction == ReactionKind::None);
        CHECK(bad_neg.reaction_id == "none" && bad_neg.label.empty() && bad_neg.emoji.empty());
        CHECK(bad_neg.trigger_id == 0 && bad_neg.seq == 2 && bad_neg.timestamp_ms == 1100);

        const auto good = trig.trigger_manual(ReactionKind::Hearts, 1200);
        CHECK(good.active && good.reaction == ReactionKind::Hearts && good.trigger_id == 1);
        CHECK(good.timestamp_ms == 1200 && good.seq == 3);

        const auto cleared = trig.trigger_manual(static_cast<ReactionKind>(777), 1250);
        CHECK(!cleared.active && cleared.reaction == ReactionKind::None);
        CHECK(cleared.reaction_id == "none" && cleared.label.empty() && cleared.emoji.empty());
        CHECK(cleared.trigger_id == 1 && cleared.seq == 4 && cleared.timestamp_ms == 1250);

        const auto cleared_back = trig.trigger_manual(static_cast<ReactionKind>(42), 900);
        CHECK(!cleared_back.active && cleared_back.reaction == ReactionKind::None);
        CHECK(cleared_back.trigger_id == 1 && cleared_back.seq == 5 && cleared_back.timestamp_ms == 1250);
    }

    // (b) trigger_manual() advances last_ms_ watermark
    {
        ReactionTrigger trig(cfg);
        const auto m1 = trig.trigger_manual(ReactionKind::Hearts, 5000);
        CHECK(m1.active && m1.trigger_id == 1 && m1.timestamp_ms == 5000);
        const uint64_t seq1 = m1.seq;

        const auto back_u = trig.update({tu1}, 1280, 720, 4000);
        CHECK(back_u.seq == seq1 && back_u.timestamp_ms == 5000 && back_u.active);
        CHECK(back_u.candidate_id == "none" && back_u.hold_progress == 0.0f);

        CHECK(!trig.expire_active(4500));
        CHECK(trig.state().active && trig.state().seq == seq1 && trig.state().timestamp_ms == 5000);

        const auto m2 = trig.trigger_manual(ReactionKind::Fireworks, 3000);
        CHECK(m2.active && m2.reaction == ReactionKind::Fireworks && m2.trigger_id == 2);
        CHECK(m2.timestamp_ms == 5000 && m2.seq == seq1 + 1);
        CHECK(!trig.expire_active(4999));
        CHECK(!trig.expire_active(5000));
        CHECK(!trig.expire_active(5999));
        CHECK(trig.state().active && trig.state().timestamp_ms == 5000);
        CHECK(trig.expire_active(6000));
        CHECK(!trig.state().active && trig.state().timestamp_ms == 6000);

        const auto m3 = trig.trigger_manual(ReactionKind::None, 2000);
        CHECK(!m3.active && m3.reaction == ReactionKind::None && m3.timestamp_ms == 6000);

        ReactionTrigger neg_trig(cfg);
        const auto n1 = neg_trig.trigger_manual(ReactionKind::Rain, -5000);
        CHECK(n1.active && n1.timestamp_ms == -5000);
        const auto n2 = neg_trig.trigger_manual(ReactionKind::Hearts, -6000);
        CHECK(n2.active && n2.reaction == ReactionKind::Hearts && n2.timestamp_ms == -5000);
        const auto n_back_u = neg_trig.update({tu1}, 1280, 720, -5500);
        CHECK(n_back_u.seq == n2.seq && n_back_u.timestamp_ms == -5000);
    }

    // (c) Post-update out-of-order update() after trigger_manual() & boundary invalid enum values
    {
        ReactionTrigger trig(cfg);
        const auto u0 = trig.update({tu1}, 1280, 720, 1000);
        CHECK(u0.timestamp_ms == 1000 && u0.hands_detected == 1 && u0.candidate_id == "thumbs_up");

        const auto m_post = trig.trigger_manual(ReactionKind::Fireworks, 5000);
        CHECK(m_post.active && m_post.reaction == ReactionKind::Fireworks && m_post.trigger_id == 1);
        CHECK(m_post.timestamp_ms == 5000 && m_post.candidate_id == "none" && m_post.hold_progress == 0.0f);
        const uint64_t seq_post = m_post.seq;

        for (int64_t stale_ts : {int64_t{3000}, int64_t{4999}, int64_t{900}}) {
            const auto stale = trig.update({pc1, pc2}, 1280, 720, stale_ts);
            CHECK(stale.seq == seq_post && stale.timestamp_ms == 5000);
            CHECK(stale.active && stale.reaction == ReactionKind::Fireworks);
            CHECK(stale.hands_detected == 1 && stale.candidate_id == "none" && stale.hold_progress == 0.0f);
        }

        const auto on_time = trig.update({}, 1280, 720, 5000);
        CHECK(on_time.seq == seq_post + 1 && on_time.timestamp_ms == 5000 && on_time.hands_detected == 0);

        for (int bad_val : {9, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()}) {
            const auto inv = trig.trigger_manual(static_cast<ReactionKind>(bad_val), 5100);
            CHECK(!inv.active && inv.reaction == ReactionKind::None);
            CHECK(inv.reaction_id == "none" && inv.label.empty() && inv.emoji.empty());
            CHECK(inv.trigger_id == 1 && inv.timestamp_ms == 5100);
        }
    }
}

void test_thumb_geometric_gates_and_mixed_rock_on_fallback() {
    // 13. ThumbsUp/ThumbsDown geometric rejection gates (-> Fist)
    //     and mixed 2-hand {RockOn, ThumbsUp/ThumbsDown/Peace} fallback in both hand orders
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto td1 = make_thumbs_down(350.0f, 360.0f);
    const auto td2 = make_thumbs_down(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);
    const auto rk1 = make_rock_on(350.0f, 360.0f);
    const auto rk2 = make_rock_on(850.0f, 360.0f);

    // (a) ThumbsUp isolated geometric rejection gates -> HandPose::Fist
    {
        CHECK(classify_hand_pose(make_thumbs_up(400.0f, 360.0f)) == HandPose::ThumbsUp);

        {
            HandLandmarks h = make_thumbs_up(400.0f, 360.0f);
            h.points[1] = {376.0f, 340.0f, 0.0f};
            h.points[2] = {376.0f, 300.0f, 0.0f};
            h.points[3] = {376.0f, 275.0f, 0.0f};
            h.points[4] = {376.0f, 258.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
        {
            HandLandmarks h = make_thumbs_up(400.0f, 360.0f);
            h.points[1] = {310.0f, 338.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
        {
            HandLandmarks h = make_thumbs_up(400.0f, 360.0f);
            h.points[1] = {372.0f, 390.0f, 0.0f};
            h.points[2] = {372.0f, 355.0f, 0.0f};
            h.points[3] = {372.0f, 310.0f, 0.0f};
            h.points[4] = {372.0f, 276.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
        {
            HandLandmarks h = make_thumbs_up(400.0f, 360.0f);
            h.points[1] = {436.0f, 405.0f, 0.0f};
            h.points[2] = {436.0f, 360.0f, 0.0f};
            h.points[3] = {436.0f, 310.0f, 0.0f};
            h.points[4] = {436.0f, 275.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
        {
            HandLandmarks h = make_thumbs_up(400.0f, 360.0f);
            h.points[1] = {330.0f, 415.0f, 0.0f};
            h.points[2] = {330.0f, 365.0f, 0.0f};
            h.points[3] = {330.0f, 315.0f, 0.0f};
            h.points[4] = {330.0f, 285.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            h.points[4].y = 280.0f;
            CHECK(classify_hand_pose(h) == HandPose::ThumbsUp);
        }
        {
            HandLandmarks h = make_thumbs_up(400.0f, 360.0f);
            h.points[3].y = 250.0f;
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
    }

    // (b) ThumbsDown isolated geometric rejection gates -> HandPose::Fist
    {
        CHECK(classify_hand_pose(make_thumbs_down(400.0f, 360.0f)) == HandPose::ThumbsDown);

        {
            HandLandmarks h = make_thumbs_down(400.0f, 360.0f);
            h.points[1] = {376.0f, 410.0f, 0.0f};
            h.points[2] = {376.0f, 430.0f, 0.0f};
            h.points[3] = {376.0f, 444.0f, 0.0f};
            h.points[4] = {376.0f, 458.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
        {
            HandLandmarks h = make_thumbs_down(400.0f, 360.0f);
            h.points[1] = {310.0f, 378.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
        {
            HandLandmarks h = make_thumbs_down(400.0f, 360.0f);
            h.points[1] = {372.0f, 315.0f, 0.0f};
            h.points[2] = {372.0f, 355.0f, 0.0f};
            h.points[3] = {372.0f, 385.0f, 0.0f};
            h.points[4] = {372.0f, 394.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
        {
            HandLandmarks h = make_thumbs_down(400.0f, 360.0f);
            h.points[1] = {330.0f, 300.0f, 0.0f};
            h.points[2] = {330.0f, 340.0f, 0.0f};
            h.points[3] = {330.0f, 375.0f, 0.0f};
            h.points[4] = {330.0f, 387.0f, 0.0f};
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            h.points[4].y = 391.0f;
            CHECK(classify_hand_pose(h) == HandPose::ThumbsDown);
        }
        {
            HandLandmarks h = make_thumbs_down(400.0f, 360.0f);
            h.points[3].y = 465.0f;
            CHECK(classify_hand_pose(h) == HandPose::Fist);
            CHECK(detect_reaction_candidate({h}) == ReactionKind::None);
        }
    }

    // (c) Mixed 2-hand {RockOn, ThumbsUp/ThumbsDown/Peace} fallback in both hand orders
    {
        CHECK(detect_reaction_candidate({rk1, tu2}) == ReactionKind::ThumbsUp);
        CHECK(detect_reaction_candidate({tu1, rk2}) == ReactionKind::ThumbsUp);
        CHECK(detect_reaction_candidate({rk1, td2}) == ReactionKind::ThumbsDown);
        CHECK(detect_reaction_candidate({td1, rk2}) == ReactionKind::ThumbsDown);
        CHECK(detect_reaction_candidate({rk1, pc2}) == ReactionKind::Balloons);
        CHECK(detect_reaction_candidate({pc1, rk2}) == ReactionKind::Balloons);

        const auto palm2 = make_open_palm(850.0f, 360.0f);
        const auto fist2 = make_fist(850.0f, 360.0f);
        const auto unk2 = make_unknown_pose(850.0f, 360.0f);
        CHECK(detect_reaction_candidate({rk1, palm2}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({palm2, rk1}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({rk1, fist2}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({fist2, rk1}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({rk1, unk2}) == ReactionKind::None);
        CHECK(detect_reaction_candidate({unk2, rk1}) == ReactionKind::None);

        ReactionTrigger t_mix;
        const auto m_ab = t_mix.update({rk1, pc2}, 1280, 720, 1000);
        CHECK(m_ab.hands_detected == 2 && m_ab.candidate_id == "balloons");
        CHECK(m_ab.hand_poses.size() == 2 &&
              m_ab.hand_poses[0] == "rock_on" && m_ab.hand_poses[1] == "peace");
        const auto m_ba = t_mix.update({pc1, rk2}, 1280, 720, 1033);
        CHECK(m_ba.hands_detected == 2 && m_ba.candidate_id == "balloons");
        CHECK(m_ba.hand_poses.size() == 2 &&
              m_ba.hand_poses[0] == "peace" && m_ba.hand_poses[1] == "rock_on");
    }
}

void test_monotonic_manual_cooldown_and_post_dropout_recovery() {
    const auto tu1 = make_thumbs_up(350.0f, 360.0f);
    const auto tu2 = make_thumbs_up(850.0f, 360.0f);
    const auto pc1 = make_peace(350.0f, 360.0f);
    const auto pc2 = make_peace(850.0f, 360.0f);

    // (a) !had_prev backwards trigger_manual() enforces half-cooldown from monotonic effective_ms
    {
        ReactionConfig cfg;
        cfg.hold_ms = 300;
        cfg.cooldown_ms = 2000;
        cfg.duration_ms = 1000;
        cfg.flicker_ms = 250;
        cfg.release_ms = 200;
        ReactionTrigger trig(cfg);

        trig.update({}, 1280, 720, 5000);
        const auto m = trig.trigger_manual(ReactionKind::Hearts, 1000);
        CHECK(m.active && m.reaction == ReactionKind::Hearts && m.trigger_id == 1 && m.timestamp_ms == 5000);

        // Cooldown lasts until 5000 + 2000/2 = 6000; gestures before 6000 stay blocked.
        const auto blocked_mid = trig.update({tu1}, 1280, 720, 5500);
        CHECK(blocked_mid.active && blocked_mid.hold_progress == 0.0f && blocked_mid.trigger_id == 1);
        const auto blocked_edge = trig.update({tu1}, 1280, 720, 5999);
        CHECK(blocked_edge.active && blocked_edge.hold_progress == 0.0f && blocked_edge.trigger_id == 1);

        // At 6000 both active window and half-cooldown end; fresh hold starts and fires at 6300.
        const auto start = trig.update({tu1}, 1280, 720, 6000);
        CHECK(!start.active && start.candidate_id == "thumbs_up" &&
              start.hold_progress == 0.0f && start.trigger_id == 1);
        CHECK(!trig.update({tu1}, 1280, 720, 6299).active);
        const auto fired = trig.update({tu1}, 1280, 720, 6300);
        CHECK(fired.active && fired.reaction == ReactionKind::ThumbsUp && fired.trigger_id == 2);
    }

    // (b) Expired post-dropout recovery restarts a fresh hold timer instead of firing immediately
    {
        ReactionConfig cfg;
        cfg.hold_ms = 400;
        cfg.cooldown_ms = 2000;
        cfg.duration_ms = 1000;
        cfg.flicker_ms = 250;
        cfg.release_ms = 200;
        ReactionTrigger trig(cfg);

        CHECK(trig.update({pc1}, 1280, 720, 1000).candidate_id == "balloons");
        CHECK(trig.update({pc1}, 1280, 720, 1150).hold_progress > 0.3f);
        const auto drop = trig.update({}, 1280, 720, 1350);
        CHECK(!drop.active && drop.candidate_id == "balloons");

        // Returning at 1401 is 251 ms (> flicker_ms) after last-seen 1150 -> must restart hold timer.
        const auto restart = trig.update({pc1}, 1280, 720, 1401);
        CHECK(!restart.active && restart.trigger_id == 0 &&
              restart.candidate_id == "balloons" && restart.hold_progress == 0.0f);
        CHECK(!trig.update({pc1}, 1280, 720, 1800).active);
        const auto fired = trig.update({pc1}, 1280, 720, 1801);
        CHECK(fired.active && fired.reaction == ReactionKind::Balloons && fired.trigger_id == 1);
    }

    // (c) Expired post-dropout 2-hand promotion does not fire instantaneously
    {
        ReactionConfig cfg;
        cfg.hold_ms = 400;
        cfg.cooldown_ms = 2000;
        cfg.duration_ms = 1000;
        cfg.flicker_ms = 250;
        cfg.release_ms = 200;
        ReactionTrigger trig(cfg);

        CHECK(trig.update({tu1}, 1280, 720, 1000).candidate_id == "thumbs_up");
        CHECK(trig.update({tu1}, 1280, 720, 1150).hold_progress > 0.3f);
        const auto drop = trig.update({}, 1280, 720, 1350);
        CHECK(!drop.active && drop.candidate_id == "thumbs_up");

        // 2-hand promotion arriving at 1420 (> flicker_ms after 1150) starts a fresh hold timer.
        const auto prom = trig.update({tu1, tu2}, 1280, 720, 1420);
        CHECK(!prom.active && prom.trigger_id == 0 &&
              prom.candidate_id == "fireworks" && prom.hold_progress == 0.0f);
        CHECK(!trig.update({tu1, tu2}, 1280, 720, 1819).active);
        const auto fired = trig.update({tu1, tu2}, 1280, 720, 1820);
        CHECK(fired.active && fired.reaction == ReactionKind::Fireworks && fired.trigger_id == 1);
    }

    // (d) Steady hold across intervals > flicker_ms with no intermediate None dropout still fires
    {
        ReactionConfig cfg;
        cfg.hold_ms = 750;
        cfg.cooldown_ms = 2000;
        cfg.duration_ms = 1000;
        cfg.flicker_ms = 200;
        cfg.release_ms = 200;
        ReactionTrigger trig(cfg);

        CHECK(trig.update({tu1}, 1280, 720, 1000).candidate_id == "thumbs_up");
        const auto mid = trig.update({tu1}, 1280, 720, 1400);
        CHECK(!mid.active && mid.candidate_id == "thumbs_up" && mid.hold_progress > 0.5f);
        const auto fired = trig.update({tu1}, 1280, 720, 1750);
        CHECK(fired.active && fired.reaction == ReactionKind::ThumbsUp && fired.trigger_id == 1);

        // Also preserve seamless 1-hand -> 2-hand promotion across coarse intervals without None.
        ReactionTrigger prom_trig(cfg);
        CHECK(prom_trig.update({pc1}, 1280, 720, 1000).candidate_id == "balloons");
        const auto p_mid = prom_trig.update({pc1, pc2}, 1280, 720, 1400);
        CHECK(!p_mid.active && p_mid.candidate_id == "confetti" && p_mid.hold_progress > 0.5f);
        const auto p_fired = prom_trig.update({pc1, pc2}, 1280, 720, 1750);
        CHECK(p_fired.active && p_fired.reaction == ReactionKind::Confetti && p_fired.trigger_id == 1);
    }
}

// Every value that --reaction-hold-ms and --reaction-cooldown-ms accept is used as given.
void test_wide_hold_and_cooldown_values() {
    const auto thumb = make_thumbs_up(350.0f, 360.0f);

    ReactionConfig instant;
    instant.hold_ms = 0;
    instant.cooldown_ms = 0;
    ReactionTrigger t0(instant);
    CHECK(t0.update({}, 1280, 720, 900).hold_progress == 0.0f);
    const auto first = t0.update({thumb}, 1280, 720, 1000);
    CHECK(first.trigger_id == 1 && first.hold_progress == 1.0f);
    // Without a cooldown the hand must still leave for release_ms before it can fire again.
    CHECK(t0.update({thumb}, 1280, 720, 1100).trigger_id == 1);
    CHECK(t0.update({}, 1280, 720, 1200).hold_progress == 0.0f);
    CHECK(t0.update({}, 1280, 720, 1700).hold_progress == 0.0f);
    CHECK(t0.update({thumb}, 1280, 720, 1800).trigger_id == 2);

    ReactionConfig slow;
    slow.hold_ms = 5000;
    slow.cooldown_ms = 20000;
    ReactionTrigger t1(slow);
    t1.update({thumb}, 1280, 720, 0);
    const auto at3 = t1.update({thumb}, 1280, 720, 3000);
    CHECK(at3.trigger_id == 0 && std::abs(at3.hold_progress - 0.6f) < 1e-4f);
    CHECK(t1.update({thumb}, 1280, 720, 5000).trigger_id == 1);
    t1.update({}, 1280, 720, 5100);
    t1.update({}, 1280, 720, 5700);
    CHECK(t1.update({thumb}, 1280, 720, 24999).hold_progress == 0.0f);
    t1.update({thumb}, 1280, 720, 25000);
    CHECK(t1.update({thumb}, 1280, 720, 30000).trigger_id == 2);
}

// With --hand-skip above 1, one missed detection keeps a hold at any spacing; more start it again.
void test_missed_detections_with_hand_skip() {
    const auto thumb = make_thumbs_up(350.0f, 360.0f);
    const auto thumb2 = make_thumbs_up(850.0f, 360.0f);
    struct Case { int fps, skip; };
    for (const Case c : {Case{15, 2}, Case{15, 5}, Case{15, 15}, Case{30, 5}, Case{30, 13}, Case{30, 30},
                         Case{60, 13}, Case{60, 30}, Case{60, 60}}) {
        ReactionConfig cfg;
        cfg.sparse_detections = true;
        cfg.hold_ms = 5000LL * c.skip / c.fps; // five detections
        const auto at = [&](int i) { return 1000LL * i * c.skip / c.fps; };
        // Detections 0-3 see nothing and the gesture starts at 4; `missed` ones from 6 on do not see it.
        const auto fired_at = [&](int missed, const std::vector<HandLandmarks>& seen_when_missed) {
            ReactionTrigger t(cfg);
            for (int i = 0; i < 40; ++i) {
                const bool miss = i >= 6 && i < 6 + missed;
                const auto hands = i < 4 ? std::vector<HandLandmarks>{}
                                   : miss ? seen_when_missed : std::vector<HandLandmarks>{thumb, thumb2};
                if (t.update(hands, 1280, 720, at(i)).trigger_id > 0) return i;
            }
            return -1;
        };
        CHECK(fired_at(0, {}) == 9);
        CHECK(fired_at(1, {}) == 9);
        CHECK(fired_at(1, {thumb}) == 9); // one of the two hands missed
        // Gone for several detections: a full hold after the return, never at once.
        for (int missed = 2; missed < 12; ++missed) CHECK(fired_at(missed, {}) == 6 + missed + 5);
    }

    // The wait for a hand is limited even when detections are very rare.
    ReactionConfig cfg;
    cfg.sparse_detections = true;
    ReactionTrigger rare(cfg);
    for (const int64_t t : {0, 5000, 10000}) rare.update({}, 1280, 720, t);
    rare.update({thumb}, 1280, 720, 15000);
    rare.update({}, 1280, 720, 20000);
    CHECK(rare.update({thumb}, 1280, 720, 25000).trigger_id == 0);

    // One stall of the camera does not stretch the tolerance.
    ReactionTrigger stalled(cfg);
    for (const int64_t t : {0, 300}) stalled.update({}, 1280, 720, t);
    stalled.update({thumb}, 1280, 720, 600);
    CHECK(stalled.update({}, 1280, 720, 900).candidate_id == "thumbs_up");
    CHECK(stalled.update({}, 1280, 720, 3300).candidate_id == "none"); // after 2400 ms without a detection
    CHECK(stalled.update({thumb}, 1280, 720, 3600).trigger_id == 0);

    // Looking at every frame keeps the fixed tolerance.
    cfg.sparse_detections = false;
    ReactionTrigger every(cfg);
    for (const int64_t t : {0, 200, 400}) every.update({}, 1280, 720, t);
    every.update({thumb}, 1280, 720, 600);
    CHECK(every.update({}, 1280, 720, 800).candidate_id == "thumbs_up");
    CHECK(every.update({}, 1280, 720, 861).candidate_id == "none");
}

void test_camera_outage_during_a_gesture() {
    const std::vector<HandLandmarks> thumbs_up{make_thumbs_up(320.0f, 240.0f)};

    // Seen just before the camera was lost, a gesture must be held again afterwards
    ReactionTrigger lost;
    CHECK(lost.update(thumbs_up, 640, 480, 1000).candidate_id == "thumbs_up");
    CHECK(lost.lose_hands(1100));
    CHECK(lost.state().hands_detected == 0);
    CHECK(!lost.lose_hands(2100)); // nothing new to tell
    CHECK(!lost.update(thumbs_up, 640, 480, 5000).active);
    CHECK(!lost.update(thumbs_up, 640, 480, 5700).active);
    CHECK(lost.update(thumbs_up, 640, 480, 5750).active);

    // A running reaction still ends in time, with and without hands before the outage
    CHECK(lost.lose_hands(5800) && lost.state().active);
    CHECK(!lost.lose_hands(5750 + lost.config().duration_ms - 1));
    CHECK(lost.lose_hands(5750 + lost.config().duration_ms) && !lost.state().active);

    // Late frames are not an outage: a slow camera can still hold a gesture
    ReactionTrigger slow;
    slow.update(thumbs_up, 640, 480, 1000);
    CHECK(!slow.expire_active(1500));
    CHECK(slow.update(thumbs_up, 640, 480, 2000).active);
}

} // namespace

int main() {
    test_single_hand_poses_and_all_reaction_candidates();
    test_hold_debounce_and_two_hand_promotion();
    test_http_reactions_page_and_trigger_endpoint();
    test_state_machine_hardening_and_edge_cases();
    test_open_palm_fist_unknown_aliases_and_heart_rejections();
    test_cooldown_duration_flicker_and_json_output();
    test_non_finite_landmarks_promotions_and_escaping();
    test_pose_rejections_invariance_clamps_and_int64_spans();
    test_overlap_band_overflow_guards_and_manual_cooldown();
    test_monotonic_backwards_timestamp_guard();
    test_expire_active_lifecycle();
    test_mid_hold_switching_lasers_hearts_and_metadata_parity();
    test_trigger_manual_normalization_and_watermark();
    test_thumb_geometric_gates_and_mixed_rock_on_fallback();
    test_monotonic_manual_cooldown_and_post_dropout_recovery();
    test_wide_hold_and_cooldown_values();
    test_missed_detections_with_hand_skip();
    test_camera_outage_during_a_gesture();

    std::cout << "All 8 Apple hand gesture reaction & server tests passed!\n";
    return 0;
}
