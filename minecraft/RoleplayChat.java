package local.cardinal;

import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.Locale;
import java.util.Map;
import java.util.UUID;

/** Channel grammar for a private rehearsal, independent of the resident and its language model. */
final class RoleplayChat {
    enum Profile { OFF, LOTC, FABLES }
    enum Style { ALWAYS, EXPLICIT, QUOTATIONS }
    enum Channel {
        IC, WHISPER, QUIET, SHOUT, CONTEXT, LOCAL_OOC, WHISPER_OOC, QUIET_OOC, SHOUT_OOC, GLOBAL_OOC, DIRECT, GUEST, HELP, TRADE;
        String coordinationChannel() {
            return switch (this) {
                case DIRECT -> "whisper";
                case LOCAL_OOC, WHISPER_OOC, QUIET_OOC, SHOUT_OOC -> "looc";
                case GLOBAL_OOC -> "ooc";
                default -> null;
            };
        }
        boolean inCharacter() {
            return switch (this) { case IC, WHISPER, QUIET, SHOUT, CONTEXT -> true; default -> false; };
        }
        boolean global() {
            return switch (this) { case GLOBAL_OOC, GUEST, HELP, TRADE -> true; default -> false; };
        }
    }
    record Line(Channel channel, String words, boolean emote, String feedback) {
        static Line notice(String text) { return new Line(null, "", false, text); }
        String displayed(String name) {
            if (channel == Channel.CONTEXT) return "[Context] " + words;
            return "[" + label(channel) + "] " + name + (emote ? " " : ": ") +
                    (channel.inCharacter() && !emote ? "\"" + words + "\"" : words);
        }
    }
    private static final Map<String, Channel> LOTC = Map.ofEntries(
        Map.entry("#rp",Channel.IC), Map.entry("#w",Channel.WHISPER), Map.entry("#q",Channel.QUIET),
        Map.entry("#s",Channel.SHOUT), Map.entry("#wooc",Channel.WHISPER_OOC), Map.entry("#qooc",Channel.QUIET_OOC),
        Map.entry("#sooc",Channel.SHOUT_OOC), Map.entry("#looc",Channel.LOCAL_OOC), Map.entry("#ooc",Channel.GLOBAL_OOC),
        Map.entry("#ws",Channel.GUEST), Map.entry("#h",Channel.HELP), Map.entry("#tr",Channel.TRADE));
    private static final Map<String, Channel> FABLES = Map.of("$ic",Channel.IC,"$looc",Channel.LOCAL_OOC,"$ooc",Channel.GLOBAL_OOC,
        "$ic#w",Channel.WHISPER,"$ic#q",Channel.QUIET,"$ic#s",Channel.SHOUT);
    private static final Map<String, Channel> MODIFIERS = Map.of("#w",Channel.WHISPER,"#q",Channel.QUIET,
        "#s",Channel.SHOUT,"#contextual",Channel.CONTEXT);

    final Profile profile;
    private final Map<UUID, Channel> current = new HashMap<>();
    private final Map<UUID, Style> styles = new HashMap<>();
    private record Exchange(Channel channel,long expires) {}
    private final Map<UUID,Exchange> localConversations=new HashMap<>();
    private final Map<String, Channel> replyVolumes = new LinkedHashMap<>();
    RoleplayChat(Profile profile) { this.profile = profile; }
    void leave(UUID id) { current.remove(id); styles.remove(id); localConversations.remove(id); }
    String setStyle(UUID player,String word) {
        try {
            var style=Style.valueOf(word.toUpperCase(Locale.ROOT));
            styles.put(player,style);
            return "Emote style set to " + style.name().toLowerCase(Locale.ROOT) + ".";
        } catch (IllegalArgumentException e) { return "Choose always, explicit, or quotations."; }
    }
    void remember(String turn, Channel channel) {
        if (replyVolumes.size() >= 512) replyVolumes.remove(replyVolumes.keySet().iterator().next());
        replyVolumes.put(turn, channel == Channel.CONTEXT ? Channel.IC : channel);
    }
    Channel reply(String turn) { return replyVolumes.getOrDefault(turn, Channel.IC); }
    static boolean addressed(String words,String name) {
        return java.util.regex.Pattern.compile("(?<![\\p{L}\\p{N}_])@?"+java.util.regex.Pattern.quote(name)+"(?![\\p{L}\\p{N}_])",
            java.util.regex.Pattern.CASE_INSENSITIVE|java.util.regex.Pattern.UNICODE_CASE).matcher(words).find();
    }
    boolean receivesOoc(UUID id, Line line, String resident, boolean alone, long tick) {
        Channel channel=line.channel();
        if(channel.coordinationChannel()==null)return false;
        boolean named=addressed(line.words(),resident);
        if(channel.global())return named;
        Exchange last=localConversations.get(id);
        if(!named && !alone && (last==null || last.channel()!=channel || tick>=last.expires()))return false;
        localConversations.put(id,new Exchange(channel,tick+1200));
        return true;
    }
    static String directText(String command,String name) {
        var parts=command.strip().split("\\s+",3);
        if(parts.length!=3 || !parts[1].equalsIgnoreCase(name))return null;
        String verb=parts[0].toLowerCase(Locale.ROOT);
        if(verb.startsWith("/minecraft:"))verb="/"+verb.substring("/minecraft:".length());
        return switch(verb){case "/msg","/tell","/w" -> parts[2]; default -> null;};
    }
    static String label(Channel c) {
        return switch(c) {
            case IC -> "RP"; case GLOBAL_OOC -> "Global OOC"; case LOCAL_OOC -> "Local OOC";
            default -> c.name().toLowerCase(Locale.ROOT).replace('_',' ');
        };
    }
    int range(Channel c) {
        return switch(c) {
            case GLOBAL_OOC, GUEST, HELP, TRADE -> Integer.MAX_VALUE;
            case WHISPER, WHISPER_OOC -> 2;
            case QUIET, QUIET_OOC -> 8;
            case SHOUT, SHOUT_OOC -> profile == Profile.LOTC ? 48 : 30;
            case LOCAL_OOC -> profile == Profile.LOTC ? 20 : 10;
            default -> profile == Profile.LOTC ? 20 : 15;
        };
    }
    Line accept(UUID player, String input) {
        String[] parts = input.strip().split("\\s+", 2);
        String head = parts[0].toLowerCase(Locale.ROOT);
        String rest = parts.length == 2 ? parts[1].strip() : "";
        Channel channel = current.getOrDefault(player, Channel.IC);
        Channel selected = (profile == Profile.LOTC ? LOTC : FABLES).get(head);
        String text = input.strip();
        if (selected != null) {
            if (rest.isEmpty()) {
                current.put(player, selected);
                return Line.notice("Chat channel switched to " + label(selected) + ".");
            }
            if (profile == Profile.FABLES) return Line.notice("Enter " + head + " on its own, then type your line.");
            channel = selected;
            text = rest;
        } else if (profile == Profile.LOTC && text.startsWith("((")) {
            channel = Channel.LOCAL_OOC;
            text = text.substring(2).strip();
        } else if (profile == Profile.FABLES && channel.inCharacter() && MODIFIERS.containsKey(head)) {
            channel = MODIFIERS.get(head);
            text = rest;
        } else if (head.startsWith("#") || head.startsWith("$")) {
            return Line.notice("Unknown channel in this rehearsal.");
        }
        if (text.isBlank()) return Line.notice("Enter a line for this channel.");
        if (!channel.inCharacter()) return new Line(channel,text,false,null);
        boolean marked = text.startsWith("*") || channel == Channel.CONTEXT;
        if (text.startsWith("*")) text = text.substring(1).strip();
        if (text.isEmpty()) return Line.notice("Enter an emote after the marker.");
        String normalized = text.replace('“','"').replace('”','"');
        int open = normalized.indexOf('"');
        int close = normalized.indexOf('"', open+1);
        boolean quoted = open == 0 && close > 0 && close == text.length()-1;
        boolean mixed = open >= 0 && close > open && !quoted;
        if (quoted && !marked) text = text.substring(1,text.length()-1).strip();
        if (text.isBlank()) return Line.notice("Enter a line of speech.");
        var style=styles.getOrDefault(player,Style.ALWAYS);
        boolean narrated = marked || (mixed && (profile==Profile.FABLES || style!=Style.EXPLICIT))
                || (profile==Profile.LOTC && style==Style.ALWAYS && !quoted);
        return new Line(channel,text,narrated,null);
    }
}
